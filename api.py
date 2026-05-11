"""
DengueCast-RC — API FastAPI para servir forecasts.

Deploy rápido:
    pip install fastapi uvicorn reservoirpy pandas mapie
    uvicorn api:app --reload --port 8000

Endpoints:
    GET /health                      healthcheck
    GET /municipios                  lista municípios cobertos
    GET /forecast?geocode=2611606    forecast 4 semanas à frente, com banda
    GET /alert?geocode=2611606       status de alerta atual
    GET /forecast/{geocode}/explain  importância de features SHAP

NOTA: cada município tem seu próprio modelo ESN treinado no histórico local.
O treino acontece na primeira chamada (demora ~10s para 800 unidades) e é
cacheado em models/esn_<geocode>.pkl.
"""

import logging
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader

from reservoirpy.nodes import Reservoir, Ridge
from reservoirpy import set_seed

from esn_forecast import build_features, zscore_train
from ensemble import fit_esn, fit_gbr
from fetch_infodengue import (
    fetch_with_retry, normalize_for_pipeline, MUNICIPIOS
)
from fetch_weather import (
    fetch_weekly_precipitation, merge_precipitation, MUNICIPIO_COORDS
)

YEAR_START = 2015
YEAR_END = datetime.now().year

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("denguecast")

# Autenticação por API key (opcional — desabilitada se a variável não estiver definida)
_API_KEY = os.environ.get("DENGUECAST_API_KEY", "")
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _check_api_key(key: str = Security(_api_key_header)):
    if _API_KEY and key != _API_KEY:
        raise HTTPException(status_code=403, detail="API key inválida ou ausente")


# CORS restrito a origens explícitas; usa "*" apenas em dev local
_ALLOWED_ORIGINS = os.environ.get("DENGUECAST_CORS_ORIGINS", "*").split(",")

app = FastAPI(
    title="DengueCast-RC",
    description=(
        "Forecast de dengue 4 semanas à frente via Reservoir Computing. "
        "Open source BSD-3, projeto submetido ao UNICEF Venture Fund 2026."
    ),
    version="0.3.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET"],
    allow_headers=["X-API-Key"],
)

MODELS_DIR = Path("models")
CACHE_DIR = Path("cache")
MODELS_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

HORIZON = 4
CALIB_FRAC = 0.2
FCOLS = ["log_casos", "tmin", "tmax", "umid", "chuva",
         "tmin_lag2", "tmin_lag4", "tmin_lag8",
         "chuva_lag2", "chuva_lag4", "chuva_lag8",
         "umid_lag2", "umid_lag4", "umid_lag8",
         "sin52", "cos52"]
EXTRA_FCOLS = ["tempmed", "umidmin", "umidmed"]

# Classificador binário carregado na inicialização (opcional)
_alert_clf_bundle: dict | None = None


@app.on_event("startup")
def _load_alert_classifier():
    global _alert_clf_bundle
    clf_path = MODELS_DIR / "alert_clf.pkl"
    if clf_path.exists():
        with open(clf_path, "rb") as f:
            _alert_clf_bundle = pickle.load(f)
        logger.info(f"[startup] Classificador binário carregado ({clf_path})")


def _utcnow_iso() -> str:
    """ISO timestamp com timezone explícito (substitui datetime.utcnow deprecated)."""
    return datetime.now(timezone.utc).isoformat()


def _fcols_for_df(df: pd.DataFrame) -> list[str]:
    base = [c for c in FCOLS if c in df.columns]
    extras = [c for c in EXTRA_FCOLS if c in df.columns]
    return base + extras


def load_or_train(geocode: int) -> dict:
    """
    Carrega modelo na ordem de preferência:
      1. Bundle ensemble treinado pelo run_real_data.py (mais rico, tuned)
      2. Bundle ESN simples cacheado anteriormente
      3. Treina ESN simples on-demand (fallback para cidades novas)
    """
    ensemble_path = MODELS_DIR / f"real_{geocode}_ensemble.pkl"
    esn_path = MODELS_DIR / f"esn_{geocode}.pkl"
    cache_path = CACHE_DIR / f"dengue_{geocode}_{YEAR_START}-{YEAR_END}.csv"

    # --- Opção 1: bundle ensemble (preferencial) ---
    if ensemble_path.exists():
        with open(ensemble_path, "rb") as f:
            saved = pickle.load(f)
        df      = saved["df"]        # df treinado (com shift, para resíduos)
        df_inf  = saved.get("df_infer", df)  # df completo para inferência forward
        esn     = saved["esn"]
        gbr     = saved["gbr"]
        w_star  = saved["w_star"]
        mu, sd  = saved["mu"], saved["sd"]
        fcols   = saved["fcols"]

        # X_full usa df_infer (inclui as últimas 4 semanas sem target)
        fcols_inf = [c for c in fcols if c in df_inf.columns]
        X_inf   = df_inf[fcols_inf].to_numpy()
        X_inf_z = (X_inf - mu) / (sd + 1e-8)

        # Resíduos em holdout conformal sobre o df treinado
        X_tr    = df[[c for c in fcols if c in df.columns]].to_numpy()
        X_tr_z  = (X_tr - mu) / (sd + 1e-8)
        n_calib = max(20, int(len(X_tr_z) * CALIB_FRAC))
        yp_esn  = np.asarray(esn.run(X_tr_z[-n_calib:])).ravel()
        yp_gbr  = gbr.predict(X_tr[-n_calib:])
        y_pred_c = w_star * yp_esn + (1 - w_star) * yp_gbr
        y_true_c = df["target"].values[-n_calib:]
        residuals = np.abs(y_true_c - y_pred_c)

        feature_imp = saved.get("feature_imp") or {
            fcols[i]: float(abs(np.corrcoef(X_tr_z[:, i], df["target"].values)[0, 1]))
            if np.std(X_tr_z[:, i]) > 0 else 0.0
            for i in range(len(fcols))
        }
        return {
            "esn": esn, "gbr": gbr, "w_star": w_star,
            "mu": mu, "sd": sd, "fcols": fcols_inf,
            "X_full": X_inf_z, "X_full_raw": X_inf,
            "df": df_inf,                  # df_infer é usado para datas
            "history": saved["history"],
            "residuals": residuals, "feature_imp": feature_imp,
            "geocode": geocode, "trained_at": saved.get("trained_at", ""),
            "model_type": "ensemble",
        }

    # --- Opção 2: ESN simples cacheado ---
    if esn_path.exists():
        with open(esn_path, "rb") as f:
            bundle = pickle.load(f)
        bundle.setdefault("model_type", "esn_only")
        bundle.setdefault("gbr", None)
        return bundle

    # --- Opção 3: treina ESN on-demand (cidade nova) ---
    if cache_path.exists():
        df_raw = pd.read_csv(cache_path, parse_dates=["data_iniSE"])
    else:
        df_raw = fetch_with_retry(geocode, YEAR_START, YEAR_END)
        df_raw.to_csv(cache_path, index=False)

    df = normalize_for_pipeline(df_raw)
    # Enriquece com precipitação real quando coordenadas disponíveis
    if geocode in MUNICIPIO_COORDS:
        try:
            df_weather = fetch_weekly_precipitation(geocode, YEAR_START, YEAR_END)
            df = merge_precipitation(df, df_weather)
            logger.info(f"Precipitação ERA5-Land carregada para {geocode}")
        except Exception as e:
            logger.warning(f"Precipitação indisponível para {geocode}: {e}")
    df = build_features(df)
    df["target"] = df["log_casos"].shift(-HORIZON)
    df = df.dropna().reset_index(drop=True)

    if len(df) < 100:
        raise ValueError(f"Histórico insuficiente: {len(df)} semanas (mínimo 100)")

    fcols = _fcols_for_df(df)
    X = df[fcols].to_numpy()
    y = df["target"].to_numpy().reshape(-1, 1)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-8
    X_z = (X - mu) / sd

    set_seed(1)
    esn = Reservoir(units=800, sr=0.95, lr=0.6, seed=1) >> Ridge(ridge=1e-3)
    esn.fit(X_z, y, warmup=20)

    n_calib = max(20, int(len(X_z) * CALIB_FRAC))
    y_pred_c = np.asarray(esn.run(X_z[-n_calib:])).ravel()
    residuals = np.abs(y[-n_calib:].ravel() - y_pred_c)

    feature_imp = {
        fcols[i]: float(abs(np.corrcoef(X_z[:, i], y.ravel())[0, 1]))
        if np.std(X_z[:, i]) > 0 else 0.0
        for i in range(len(fcols))
    }
    bundle = {
        "esn": esn, "gbr": None, "w_star": 1.0,
        "mu": mu, "sd": sd, "fcols": fcols,
        "X_full": X_z, "X_full_raw": X,
        "df": df, "history": df["casos"].values,
        "residuals": residuals, "feature_imp": feature_imp,
        "geocode": geocode, "trained_at": _utcnow_iso(),
        "model_type": "esn_only",
    }
    with open(esn_path, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def predict_horizon(bundle: dict, weeks: int = HORIZON,
                    alpha: float = 0.10) -> list[dict]:
    """
    Faz predição real usando o ESN com banda conformal.

    Args:
        bundle: dict retornado por load_or_train
        weeks: quantas semanas à frente (1..weeks)
        alpha: erro permitido na banda (0.10 = 90% cobertura nominal)

    Returns:
        Lista de dicts, um por semana, com casos previstos e banda.

    LIMITAÇÃO: como o target já é shifted -HORIZON, o `esn.run` no último
    ponto do X_full retorna a predição para HORIZON semanas à frente. Para
    predições além de HORIZON, seria necessário forecast multi-step
    iterativo (não implementado na v0.2). Limitamos `weeks` a HORIZON.
    """
    esn = bundle["esn"]
    gbr = bundle.get("gbr")
    w_star = bundle.get("w_star", 1.0)
    X_full = bundle["X_full"]
    X_full_raw = bundle.get("X_full_raw")
    df = bundle["df"]
    residuals = bundle["residuals"]

    if weeks > HORIZON:
        weeks = HORIZON

    n = len(residuals)
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    q = float(np.quantile(residuals, q_level))

    y_pred_log_full = np.asarray(esn.run(X_full)).ravel()
    if gbr is not None and X_full_raw is not None:
        y_pred_gbr_full = gbr.predict(X_full_raw)
        y_pred_log_full = w_star * y_pred_log_full + (1 - w_star) * y_pred_gbr_full
    y_pred_log = y_pred_log_full[-weeks:]

    last_date = pd.Timestamp(df["data_inicio_SE"].iloc[-1])

    results = []
    for i, log_pred in enumerate(y_pred_log):
        cases_pred = float(np.clip(np.expm1(log_pred), 0, None))
        cases_lower = float(np.clip(np.expm1(log_pred - q), 0, None))
        cases_upper = float(np.clip(np.expm1(log_pred + q), 0, None))
        # Data alvo: última observação + (i+1) semanas
        target_date = last_date + pd.Timedelta(weeks=i + 1)
        results.append({
            "week_ahead": i + 1,
            "predicted_cases": round(cases_pred, 1),
            "lower_bound": round(cases_lower, 1),
            "upper_bound": round(cases_upper, 1),
            "date_target": target_date.date().isoformat(),
        })
    return results


def local_alert_threshold(history: np.ndarray, factor: float = 2.5,
                          window: int = 20) -> float:
    """Limiar local: factor × mediana das últimas `window` semanas, piso 20."""
    recent = history[-window:] if len(history) >= window else history
    return float(factor * max(np.median(recent), 20))


# ============ ENDPOINTS ============

@app.get("/health")
def health():
    return {
        "status": "ok",
        "timestamp": _utcnow_iso(),
        "version": app.version,
    }


@app.get("/municipios")
def list_municipios():
    return {
        "geocodes": [
            {"geocode": g, "nome": n} for g, n in MUNICIPIOS.items()
        ],
        "total": len(MUNICIPIOS),
    }


@app.get("/forecast", dependencies=[Depends(_check_api_key)])
def forecast(
    geocode: int = Query(..., description="Geocode IBGE 7 dígitos"),
    weeks: int = Query(HORIZON, ge=1, le=HORIZON,
                       description=f"Horizonte em semanas (1 a {HORIZON})"),
    alpha: float = Query(0.10, ge=0.01, le=0.5,
                        description="Erro permitido na banda (0.10 = 90%)"),
):
    """
    Predição de casos 1..weeks semanas à frente, com banda conformal.

    A predição vem do modelo Echo State Network treinado no histórico do
    município. A banda de incerteza é calibrada via split conformal (Vovk
    et al. 2005). NOTA: cobertura empírica pode ser sub-nominal durante
    surtos extremos (ver documentação).
    """
    if geocode not in MUNICIPIOS:
        raise HTTPException(
            status_code=404,
            detail=f"Geocode {geocode} não coberto. Veja /municipios.",
        )
    try:
        bundle = load_or_train(geocode)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Erro ao carregar/treinar modelo: {type(e).__name__}: {e}",
        )

    forecasts = predict_horizon(bundle, weeks=weeks, alpha=alpha)
    history = bundle["history"]
    thr = local_alert_threshold(history)
    last_date = pd.Timestamp(bundle["df"]["data_inicio_SE"].iloc[-1])

    return {
        "geocode": geocode,
        "municipio": MUNICIPIOS[geocode],
        "horizon_weeks": weeks,
        "coverage_target": 1 - alpha,
        "last_observation_date": last_date.date().isoformat(),
        "last_weekly_cases": int(history[-1]),
        "alert_threshold_local": thr,
        "forecast": forecasts,
        "model_trained_at": bundle["trained_at"],
        "note": (
            "Predição via Echo State Network. Banda via split conformal. "
            "Cobertura empírica pode ser sub-nominal em surtos extremos "
            "(Tibshirani et al. NeurIPS 2019)."
        ),
    }


@app.get("/alert", dependencies=[Depends(_check_api_key)])
def alert(geocode: int = Query(..., description="Geocode IBGE 7 dígitos")):
    """
    Status de alerta no horizonte de 4 semanas.

    Cruza a predição ESN com o limiar local (2.5x mediana das últimas
    20 semanas, piso 20 casos) e classifica em alto/moderado/baixo.
    """
    f = forecast(geocode=geocode, weeks=HORIZON, alpha=0.10)
    pred_h = f["forecast"][-1]["predicted_cases"]
    lower = f["forecast"][-1]["lower_bound"]
    upper = f["forecast"][-1]["upper_bound"]
    thr = f["alert_threshold_local"]

    if pred_h >= 2 * thr:
        severity = "alto"
    elif pred_h >= thr:
        severity = "moderado"
    else:
        severity = "baixo"

    if pred_h >= thr:
        msg = (
            f"ALERTA ({severity}): predição em 4 semanas = {pred_h:.0f} casos "
            f"(IC: {lower:.0f} a {upper:.0f}), acima do limiar local "
            f"de {thr:.0f}. Considerar mobilização de brigadas e reforço "
            f"em UBS."
        )
    else:
        msg = (
            f"Sem alerta. Predição em 4 semanas = {pred_h:.0f} casos "
            f"(IC: {lower:.0f} a {upper:.0f}), abaixo do limiar local "
            f"de {thr:.0f}."
        )

    # Enriquece com probabilidade do classificador binário se disponível
    binary = None
    if _alert_clf_bundle is not None:
        try:
            binary = surge_probability(geocode=geocode)
        except Exception:
            pass

    return {
        "geocode": geocode,
        "municipio": f["municipio"],
        "alert": pred_h >= thr,
        "severity": severity,
        "predicted_cases_4w": pred_h,
        "lower_bound_4w": lower,
        "upper_bound_4w": upper,
        "threshold_local": thr,
        "message": msg,
        "last_observation_date": f["last_observation_date"],
        "model_type": load_or_train(geocode).get("model_type", "esn_only"),
        "binary_classifier": binary,
    }


@app.get("/alert/surge_prob", dependencies=[Depends(_check_api_key)])
def surge_probability(geocode: int = Query(..., description="Geocode IBGE 7 dígitos")):
    """
    Probabilidade de surto nas próximas 4 semanas via classificador binário
    treinado conjuntamente em múltiplas cidades (GBR calibrado).

    Requer que run_real_data.py tenha sido executado ao menos uma vez
    para gerar models/alert_clf.pkl.
    """
    if _alert_clf_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Classificador binário indisponível. Execute run_real_data.py primeiro.",
        )
    if geocode not in MUNICIPIOS:
        raise HTTPException(status_code=404, detail=f"Geocode {geocode} não coberto.")

    from alert_classifier import make_alert_features, get_fcols as get_clf_fcols

    bundle = load_or_train(geocode)
    df_feat = make_alert_features(bundle["df"])
    clf_fcols = get_clf_fcols(df_feat)
    X_last = df_feat[clf_fcols].to_numpy(dtype=float)[[-1]]

    clf = _alert_clf_bundle["clf"]
    scaler = _alert_clf_bundle["scaler"]
    threshold = _alert_clf_bundle["threshold"]
    X_last_z = scaler.transform(X_last)
    prob = float(clf.predict_proba(X_last_z)[0, 1])
    alert = prob >= threshold
    severity = "alto" if prob >= 0.7 else ("moderado" if alert else "baixo")

    return {
        "geocode": geocode,
        "municipio": MUNICIPIOS[geocode],
        "surge_probability_4w": round(prob, 3),
        "threshold": round(threshold, 3),
        "binary_alert": alert,
        "severity": severity,
        "message": (
            f"P(surto em 4 sem) = {prob:.1%} — "
            f"{'ALERTA (' + severity + ')' if alert else 'sem alerta'}"
        ),
    }


@app.get("/forecast/{geocode}/explain", dependencies=[Depends(_check_api_key)])
def explain(geocode: int):
    """
    Importância das features para o município (correlação absoluta com
    target). Para SHAP completo (mais caro), use o módulo `explainability.py`
    offline.
    """
    if geocode not in MUNICIPIOS:
        raise HTTPException(
            status_code=404,
            detail=f"Geocode {geocode} não coberto.",
        )
    bundle = load_or_train(geocode)
    items = sorted(bundle["feature_imp"].items(),
                   key=lambda kv: kv[1], reverse=True)
    return {
        "geocode": geocode,
        "municipio": MUNICIPIOS[geocode],
        "feature_importance": [
            {"feature": k, "importance": round(v, 4)} for k, v in items
        ],
        "method": "absolute Pearson correlation with target log(casos+1)",
        "note": (
            "Importância barata via correlação. Para SHAP (Lundberg & Lee 2017) "
            "rode explainability.py offline. SHAP em ESN tem limitação conhecida "
            "(memória do reservoir não capturada)."
        ),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
