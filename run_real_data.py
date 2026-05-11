"""
Pipeline end-to-end: baixa dados reais da InfoDengue para N municípios,
roda ESN em cada, e gera relatório comparativo.

Pensado para RODAR UMA VEZ na sua máquina local (ou Google Colab) antes
de investir no MVP completo. Tempo estimado: ~15 minutos.

USO:
    python run_real_data.py

Executará em três cidades com perfis epidemiológicos distintos:
- Recife (Nordeste costeiro, sazonalidade forte)
- Campinas (Sudeste, surtos irregulares)
- Rio Branco (Amazônia, impacto de queimadas — alinhamento UNICEF)
"""

import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

YEAR_START = 2015
YEAR_END = datetime.now().year

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reservoirpy import set_seed

MODELS_DIR = Path("models")

from fetch_infodengue import (
    fetch_infodengue_city, normalize_for_pipeline, MUNICIPIOS, fetch_with_retry
)
from fetch_weather import (
    fetch_weekly_precipitation, merge_precipitation, MUNICIPIO_COORDS
)
from esn_forecast import build_features, zscore_train, metrics
from ensemble import fit_esn, fit_gbr, find_optimal_weights
from leadtime_final import (
    find_onsets, evaluate_alerts, local_threshold, WIN, N_CONSEC
)

import warnings
warnings.filterwarnings("ignore")


MUNICIPIOS_ALVO = [
    (2611606, "Recife-PE"),
    (3509502, "Campinas-SP"),
    (1200401, "Rio Branco-AC"),  # Amazônia, fit UNICEF
]

TUNE_GRID = [
    {"units": 300, "sr": 0.70, "lr": 0.3, "ridge": 1e-3},
    {"units": 300, "sr": 0.95, "lr": 0.6, "ridge": 1e-3},
    {"units": 500, "sr": 0.95, "lr": 0.3, "ridge": 1e-3},
    {"units": 500, "sr": 1.05, "lr": 0.6, "ridge": 1e-3},
    {"units": 800, "sr": 0.70, "lr": 0.1, "ridge": 1e-3},
    {"units": 800, "sr": 0.95, "lr": 0.6, "ridge": 1e-3},
    {"units": 800, "sr": 0.95, "lr": 0.1, "ridge": 1e-3},
    {"units": 800, "sr": 1.05, "lr": 0.3, "ridge": 1e-3},
]

BASE_FCOLS = [
    "log_casos", "tmin", "tmax", "umid", "chuva",
    "tmin_lag2", "tmin_lag4", "tmin_lag8",
    "chuva_lag2", "chuva_lag4", "chuva_lag8",
    "umid_lag2", "umid_lag4", "umid_lag8",
    "sin52", "cos52",
]
EXTRA_FCOLS = ["tempmed", "umidmin", "umidmed"]


def get_feature_cols(df):
    """Retorna features presentes e com variância > 0.

    Exclui automaticamente colunas constantes (ex.: chuva=0.0 sempre que a
    API InfoDengue não fornece precipitação) para não adicionar dimensões
    espúrias ao modelo.
    """
    available_extras = [c for c in EXTRA_FCOLS if c in df.columns]
    candidates = BASE_FCOLS + available_extras
    return [c for c in candidates if c in df.columns and df[c].std() > 0]


def tune_esn_for_city(X_train_z, y_train, val_weeks=52):
    """Mini grid-search na última val_weeks do treino. Retorna melhor config."""
    if len(X_train_z) < val_weeks + 80:
        return TUNE_GRID[5]  # default: 800u
    split = len(X_train_z) - val_weeks
    X_t, X_v = X_train_z[:split], X_train_z[split:]
    y_t, y_v = y_train[:split], y_train[split:]
    best_mae, best_cfg = np.inf, TUNE_GRID[5]
    for cfg in TUNE_GRID:
        esn = fit_esn(X_t, y_t, **cfg)
        y_pred = np.clip(np.expm1(np.asarray(esn.run(X_v)).ravel()), 0, None)
        y_true = np.expm1(y_v.ravel())
        mae = np.mean(np.abs(y_true - y_pred))
        if mae < best_mae:
            best_mae, best_cfg = mae, cfg
    return best_cfg


def _compute_residuals(esn, gbr, w_star, X_z, X_raw, y):
    """Resíduos do ensemble num holdout (para banda conformal na API)."""
    yp_esn = np.asarray(esn.run(X_z)).ravel()
    yp_gbr = gbr.predict(X_raw)
    y_pred = w_star * yp_esn + (1 - w_star) * yp_gbr
    return np.abs(y.ravel() - y_pred)


def train_and_eval_esn(df, geocode=None, horizon=4, test_weeks=104):
    """Treina Ensemble ESN+GBR com tuning por cidade.

    Usa cache em models/real_<geocode>_ensemble.pkl para evitar retreino
    desnecessário. Passa geocode=None para desabilitar cache.
    """
    cache_path = MODELS_DIR / f"real_{geocode}_ensemble.pkl" if geocode else None

    df = build_features(df)
    # Guarda df completo (sem shift) para inferência na API
    df_infer = df.copy()
    df["target"] = df["log_casos"].shift(-horizon)
    df = df.dropna().reset_index(drop=True)

    if len(df) < 200:
        return None, "série curta demais"

    fcols = get_feature_cols(df)
    X = df[fcols].to_numpy()
    y = df["target"].to_numpy().reshape(-1, 1)
    split = len(df) - test_weeks
    if split < 100:
        return None, "dados de treino insuficientes"

    X_tr, X_te = X[:split], X[split:]
    y_tr = y[:split]
    y_te_cases = np.expm1(y[split:]).ravel()
    X_tr_z, X_te_z, mu, sd = zscore_train(X_tr, X_te)

    # --- Cache hit: pula tuning e retreino ---
    if cache_path and cache_path.exists():
        print(f"  Carregando modelo do cache: {cache_path.name}")
        with open(cache_path, "rb") as f:
            saved = pickle.load(f)
        esn, gbr, w_star, best_cfg = (
            saved["esn"], saved["gbr"], saved["w_star"], saved["best_cfg"]
        )

    else:
        # [1/3] Mini tuning por cidade
        print(f"  [1/3] Tuning ESN ({len(TUNE_GRID)} configs, val=52 semanas)...")
        best_cfg = tune_esn_for_city(X_tr_z, y_tr)
        print(f"         Melhor: units={best_cfg['units']} sr={best_cfg['sr']} "
              f"lr={best_cfg['lr']}")

        # [2/3] Peso via holdout temporal (sem leakage)
        print(f"  [2/3] Treinando ESN + GBR, peso via holdout...")
        val_w = min(52, split // 5)
        t_end = split - val_w
        X_t, X_v = X_tr[:t_end], X_tr[t_end:]
        y_t, y_v = y_tr[:t_end], y_tr[t_end:]
        X_t_z, X_v_z, *_ = zscore_train(X_t, X_v)

        esn_val = fit_esn(X_t_z, y_t, **best_cfg)
        gbr_val = fit_gbr(X_t, y_t)
        yp_esn_v = np.asarray(esn_val.run(X_v_z)).ravel()
        yp_gbr_v = gbr_val.predict(X_v)
        w_star, _ = find_optimal_weights(yp_esn_v, yp_gbr_v, y_v.ravel())
        w_star = float(np.clip(w_star, 0.2, 0.8))
        print(f"  [3/3] Peso (holdout): ESN={w_star:.2f} GBR={1-w_star:.2f}")

        # Modelos finais treinados no treino completo
        esn = fit_esn(X_tr_z, y_tr, **best_cfg)
        gbr = fit_gbr(X_tr, y_tr)

        # Salva bundle completo para API e reruns
        if cache_path:
            MODELS_DIR.mkdir(exist_ok=True)
            n_calib = max(20, split // 5)
            residuals = _compute_residuals(
                esn, gbr, w_star,
                X_tr_z[-n_calib:], X_tr[-n_calib:], y_tr[-n_calib:]
            )
            feature_imp = {
                fcols[i]: float(abs(np.corrcoef(X_tr_z[:, i], y_tr.ravel())[0, 1]))
                if np.std(X_tr_z[:, i]) > 0 else 0.0
                for i in range(len(fcols))
            }
            with open(cache_path, "wb") as f:
                pickle.dump({
                    "esn": esn, "gbr": gbr, "w_star": w_star, "best_cfg": best_cfg,
                    "mu": mu, "sd": sd, "fcols": fcols,
                    "history": df_infer["casos"].values,
                    "df": df, "split": split,
                    "df_infer": df_infer,   # df completo para inferência forward
                    "residuals": residuals,
                    "feature_imp": feature_imp,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                }, f)
            print(f"  Modelo salvo: {cache_path.name}")

    yp_esn_te = np.asarray(esn.run(X_te_z)).ravel()
    yp_gbr_te = gbr.predict(X_te)
    y_pred_log = w_star * yp_esn_te + (1 - w_star) * yp_gbr_te
    y_pred = np.clip(np.expm1(y_pred_log), 0, None)

    err = metrics(y_te_cases, y_pred)
    err["Pearson"] = float(np.corrcoef(y_pred, y_te_cases)[0, 1]) \
        if np.std(y_pred) > 0 else np.nan

    onsets = find_onsets(y_te_cases)
    alert_eval = evaluate_alerts(y_pred, y_te_cases, onsets)

    return {
        "df": df, "split": split,
        "y_te_cases": y_te_cases, "y_pred": y_pred,
        "err": err, "alert_eval": alert_eval,
        "onsets": onsets, "horizon": horizon,
        "best_cfg": best_cfg, "w_star": w_star,
        "features": fcols,
    }, None


def plot_city(city_name, result, out_path):
    y_te = result["y_te_cases"]
    y_pr = result["y_pred"]
    df = result["df"]
    split = result["split"]
    dates = df["data_inicio_SE"].iloc[split:].values
    test_weeks = len(y_te)
    thr_series = [local_threshold(y_te, t) if t >= WIN else np.nan
                  for t in range(test_weeks)]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    ax = axes[0]
    ax.plot(dates, y_te, "k-", lw=2, label="Casos reais")
    ax.plot(dates, y_pr, "C0-", lw=1.5, alpha=0.85, label=f"ESN h={result['horizon']}")
    ax.plot(dates, thr_series, "--", color="orange", lw=1, alpha=0.7, label="Limiar local")

    r = result["alert_eval"]
    for a in r["alerts"]:
        is_tp = a not in r["fp"]
        ax.scatter(dates[a], y_pr[a] * 1.1,
                   marker="v" if is_tp else "x",
                   s=120, c="darkgreen" if is_tp else "purple",
                   edgecolors="black", linewidths=1, zorder=10)
    for o in result["onsets"]:
        ax.axvline(dates[o], color="red", alpha=0.4, lw=1.5)

    e = result["err"]
    cfg = result.get("best_cfg", {})
    w = result.get("w_star", 0.8)
    title = (f"{city_name}  —  MAE={e['MAE']:.0f}  MAPE={e['MAPE%']:.1f}%  "
             f"r={e['Pearson']:.2f}  F1={r['f1']:.2f}  lead={r['mean_lead']:.1f}sem\n"
             f"Ensemble ESN(u={cfg.get('units','?')},sr={cfg.get('sr','?')})×{w:.2f} "
             f"+ GBR×{1-w:.2f}")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Casos semanais")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.semilogy(dates, np.clip(y_te, 1, None), "k-", lw=2, label="Real")
    ax2.semilogy(dates, np.clip(y_pr, 1, None), "C0-", lw=1.5, label="ESN")
    ax2.set_ylabel("Casos (log)")
    ax2.set_xlabel("Data")
    ax2.legend()
    ax2.grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close()


def main():
    print("=== DengueCast-RC: avaliação em 3 municípios reais ===\n")
    print("Este script requer acesso à internet ao info.dengue.mat.br.\n")

    os.makedirs("cache", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    all_results = {}
    all_norms = {}   # df_norm por cidade, para o classificador binário
    summary = []

    for geocode, city in MUNICIPIOS_ALVO:
        print(f"\n[{city}] geocode {geocode}")
        cache_path = f"cache/dengue_{geocode}_{YEAR_START}-{YEAR_END}.csv"

        if os.path.exists(cache_path):
            print(f"  Usando cache: {cache_path}")
            df_raw = pd.read_csv(cache_path, parse_dates=["data_iniSE"])
        else:
            try:
                df_raw = fetch_with_retry(geocode, YEAR_START, YEAR_END)
                df_raw.to_csv(cache_path, index=False)
            except Exception as e:
                print(f"  ✗ Falhou: {e}")
                summary.append({"city": city, "status": f"erro: {e}"})
                continue

        df_norm = normalize_for_pipeline(df_raw)

        # Enriquece com precipitação real (Open-Meteo ERA5-Land)
        if geocode in MUNICIPIO_COORDS:
            try:
                df_weather = fetch_weekly_precipitation(
                    geocode, YEAR_START, YEAR_END
                )
                df_norm = merge_precipitation(df_norm, df_weather)
                precip_stats = f"chuva: {df_norm['chuva'].mean():.1f} mm/sem (média)"
            except Exception as e:
                print(f"  ⚠ Precipitação indisponível: {e}")
                precip_stats = "chuva: placeholder 0.0"
        else:
            precip_stats = "chuva: placeholder 0.0 (geocode sem coords)"

        all_norms[city] = df_norm
        print(f"  Normalizado: {len(df_norm)} semanas "
              f"({df_norm['data_inicio_SE'].min().date()} → "
              f"{df_norm['data_inicio_SE'].max().date()})")
        print(f"  Casos totais: {int(df_norm['casos'].sum()):,} | {precip_stats}")

        result, err_msg = train_and_eval_esn(df_norm, geocode=geocode)
        if result is None:
            print(f"  ✗ Erro no modelo: {err_msg}")
            summary.append({"city": city, "status": err_msg})
            continue

        all_results[city] = result
        e = result["err"]
        a = result["alert_eval"]
        print(f"  MAE: {e['MAE']:.0f}  MAPE: {e['MAPE%']:.1f}%  "
              f"Pearson: {e['Pearson']:.2f}")
        print(f"  Alertas regressão: TP={a['tp']} FP={a['fp_count']} FN={a['fn']}  "
              f"F1={a['f1']:.2f}  lead={a['mean_lead']:.1f}sem")

        plot_city(city, result, f"reports/{city.replace(' ', '_')}.png")
        summary.append({
            "city": city,
            "status": "ok",
            "MAE": e["MAE"], "MAPE%": e["MAPE%"], "Pearson": e["Pearson"],
            "F1_reg": a["f1"], "lead_sem_reg": a["mean_lead"],
            "n_onsets": len(result["onsets"]),
            "TP": a["tp"], "FP": a["fp_count"], "FN": a["fn"],
        })

    # --- Classificador binário ---
    if all_norms:
        from alert_classifier import run_alert_classifier
        city_dfs = list(all_norms.items())
        clf, scaler, clf_results, best_thr = run_alert_classifier(
            city_dfs, out_dir="reports"
        )
        # Persiste para a API
        MODELS_DIR.mkdir(exist_ok=True)
        clf_bundle_path = MODELS_DIR / "alert_clf.pkl"
        with open(clf_bundle_path, "wb") as f:
            pickle.dump({
                "clf": clf, "scaler": scaler, "threshold": best_thr,
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }, f)
        print(f"  Classificador binário salvo: {clf_bundle_path}")
        # enriquece sumário com F1 do classificador
        for row in summary:
            city = row["city"]
            if city in clf_results:
                r = clf_results[city]
                row["F1_clf"] = r["f1"]
                row["lead_sem_clf"] = r["mean_lead"]
                row["TP_clf"] = r["tp"]
                row["FP_clf"] = r["fp"]
                row["FN_clf"] = r["fn"]

    # relatório final
    print("\n\n" + "=" * 75)
    print("RESUMO FINAL — avaliação em dados reais InfoDengue")
    print("=" * 75)
    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))
    df_sum.to_csv("reports/summary.csv", index=False)
    print("\nSalvo em reports/summary.csv e reports/<cidade>.png")

    # veredicto considerando o melhor entre regressão e classificador
    print("\n=== VEREDICTO ===")
    viable = [r for r in summary if r.get("status") == "ok"]
    if not viable:
        print("✗ NÃO VIÁVEL: nenhuma cidade rodou com sucesso.")
        return

    f1_reg = np.mean([r.get("F1_reg", 0) for r in viable])
    f1_clf = np.mean([r.get("F1_clf", 0) for r in viable])
    best_f1 = max(f1_reg, f1_clf)
    best_label = "classificador binário" if f1_clf >= f1_reg else "regressão+threshold"
    avg_lead = np.mean([r.get("lead_sem_clf", r.get("lead_sem_reg", 0))
                        for r in viable if r.get("lead_sem_clf", 0) > 0] or [0])

    print(f"  Regressão+threshold:    F1 médio={f1_reg:.2f}")
    print(f"  Classificador binário:  F1 médio={f1_clf:.2f}")
    print(f"  Melhor: {best_label}  (F1={best_f1:.2f}, lead={avg_lead:.1f} sem)")
    if best_f1 >= 0.5 and avg_lead >= 2:
        print(f"✓ VIÁVEL: prosseguir com MVP FastAPI/Streamlit")
    elif best_f1 >= 0.3:
        print(f"△ MARGINAL: ampliar para mais municípios no treino do classificador")
    else:
        print(f"✗ FRACO: incorporar mais cidades ou fonte de dados externa (CEMADEN)")


if __name__ == "__main__":
    main()
