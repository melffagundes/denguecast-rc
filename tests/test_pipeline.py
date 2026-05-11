"""
Testes unitários e de integração do DengueCast-RC.

Execução:
    pytest tests/ -v
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Adiciona raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from synthetic_data import generate_synthetic_dengue_series
from esn_forecast import build_features, zscore_train, metrics


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_df():
    return generate_synthetic_dengue_series(n_years=3, start_year=2020)


@pytest.fixture(scope="module")
def feature_df(synthetic_df):
    return build_features(synthetic_df)


# ── synthetic_data ────────────────────────────────────────────────────────────

def test_synthetic_series_length(synthetic_df):
    assert len(synthetic_df) == 3 * 52


def test_synthetic_columns(synthetic_df):
    required = {"data_inicio_SE", "casos", "tmin", "tmax", "umid", "chuva"}
    assert required.issubset(synthetic_df.columns)


def test_synthetic_no_negatives(synthetic_df):
    assert (synthetic_df["casos"] >= 0).all()
    assert (synthetic_df["tmin"] > 0).all()


def test_synthetic_peak_exists(synthetic_df):
    """Série deve ter pelo menos um surto (pico acima de 200 casos)."""
    assert synthetic_df["casos"].max() > 200


# ── build_features ────────────────────────────────────────────────────────────

def test_build_features_columns(feature_df):
    expected_lags = [f"tmin_lag{l}" for l in [2, 4, 8]]
    expected_lags += [f"chuva_lag{l}" for l in [2, 4, 8]]
    expected_lags += [f"umid_lag{l}" for l in [2, 4, 8]]
    for col in expected_lags + ["sin52", "cos52", "log_casos"]:
        assert col in feature_df.columns, f"Coluna ausente: {col}"


def test_build_features_no_nan(feature_df):
    assert not feature_df.isnull().any().any()


def test_build_features_sin_cos_range(feature_df):
    assert feature_df["sin52"].between(-1, 1).all()
    assert feature_df["cos52"].between(-1, 1).all()


def test_build_features_log_casos(feature_df, synthetic_df):
    expected = np.log1p(synthetic_df["casos"].iloc[8:].values)
    np.testing.assert_allclose(
        feature_df["log_casos"].values, expected[:len(feature_df)], rtol=1e-5
    )


def test_build_features_lag_shift(feature_df):
    """tmin_lag2 deve ser tmin deslocado 2 semanas (verificar via igualdade direta)."""
    # Verifica que a coluna de lag é exatamente o shift de 2 posições
    actual   = feature_df["tmin_lag2"].values
    expected = feature_df["tmin"].shift(2).dropna().values
    np.testing.assert_allclose(actual[2:], expected[:len(actual)-2], rtol=1e-5)


# ── zscore_train ──────────────────────────────────────────────────────────────

def test_zscore_no_leakage():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(10, 5, (100, 4))
    X_te = rng.normal(20, 3, (20, 4))   # distribuição diferente do treino
    X_tr_z, X_te_z, mu, sd = zscore_train(X_tr, X_te)
    # Normalização usa estatísticas do treino
    np.testing.assert_allclose(X_tr_z.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(X_tr_z.std(axis=0), 1, atol=1e-10)
    # Teste NÃO deve ter média zero (distribuição diferente)
    assert not np.allclose(X_te_z.mean(axis=0), 0, atol=0.1)


def test_zscore_returns_mu_sd():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    _, _, mu, sd = zscore_train(X, X)
    np.testing.assert_allclose(mu, [3.0, 4.0])
    np.testing.assert_allclose(sd, [np.std([1,3,5]) + 1e-8, np.std([2,4,6]) + 1e-8], rtol=1e-5)


# ── metrics ───────────────────────────────────────────────────────────────────

def test_metrics_perfect_prediction():
    y = np.array([100.0, 200.0, 300.0])
    m = metrics(y, y)
    assert m["MAE"] == pytest.approx(0.0)
    assert m["RMSE"] == pytest.approx(0.0)


def test_metrics_mape_ignores_zeros():
    """MAPE ignora valores ≤ 5 (zero e baixo) para evitar divisão por zero."""
    y_true = np.array([0.0, 100.0, 200.0])
    y_pred = np.array([50.0, 150.0, 200.0])
    m = metrics(y_true, y_pred)
    assert np.isfinite(m["MAPE%"])


def test_metrics_returns_dict():
    m = metrics(np.array([10.0, 20.0]), np.array([12.0, 18.0]))
    assert {"MAE", "RMSE", "MAPE%"}.issubset(m.keys())


# ── ESN end-to-end ────────────────────────────────────────────────────────────

def test_esn_trains_and_predicts(feature_df):
    """Pipeline completo: features → ESN → previsão → métricas razoáveis."""
    from esn_forecast import train_esn_forecast

    feature_df = feature_df.copy()
    feature_df["target"] = feature_df["log_casos"].shift(-4)
    feature_df = feature_df.dropna().reset_index(drop=True)

    fcols = ["log_casos", "tmin", "tmax", "umid", "chuva",
             "tmin_lag2", "tmin_lag4", "tmin_lag8",
             "chuva_lag2", "chuva_lag4", "chuva_lag8",
             "umid_lag2", "umid_lag4", "umid_lag8",
             "sin52", "cos52"]
    X = feature_df[fcols].to_numpy()
    y = feature_df["target"].to_numpy().reshape(-1, 1)

    split = len(feature_df) - 26
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    X_tr_z, X_te_z, *_ = zscore_train(X_tr, X_te)

    _, y_pred_te, _ = train_esn_forecast(
        X_tr_z, y_tr, X_te_z, y_te, units=100, seed=1
    )
    y_pred_cases = np.clip(np.expm1(y_pred_te), 0, None)
    y_te_cases   = np.expm1(y_te)
    m = metrics(y_te_cases, y_pred_cases)

    # Teste de sanidade: saídas válidas (não NaN/inf) e não-negativas
    assert np.isfinite(m["MAE"]), "MAE não é finito"
    assert (y_pred_cases >= 0).all(), "Predições contêm valores negativos"
    assert len(y_pred_cases) == len(y_te_cases)


# ── conformal ────────────────────────────────────────────────────────────────

def test_conformal_coverage():
    """Banda conformal deve ter cobertura empírica próxima do alvo."""
    from conformal_prediction import split_conformal_predict

    rng = np.random.default_rng(0)
    y_pred = rng.normal(100, 10, 200)
    y_true = y_pred + rng.normal(0, 15, 200)

    calib_size = 100
    y_pred_calib = y_pred[:calib_size]
    y_true_calib = y_true[:calib_size]
    y_pred_test  = y_pred[calib_size:]
    y_true_test  = y_true[calib_size:]

    alpha = 0.10
    lower, upper, _ = split_conformal_predict(
        y_pred_calib, y_true_calib, y_pred_test, alpha=alpha
    )
    coverage = np.mean((y_true_test >= lower) & (y_true_test <= upper))
    assert coverage >= (1 - alpha) - 0.05, f"Cobertura {coverage:.2%} abaixo do alvo"


# ── fetch_infodengue ─────────────────────────────────────────────────────────

def test_normalize_pipeline_columns():
    """normalize_for_pipeline deve retornar as colunas esperadas."""
    from fetch_infodengue import normalize_for_pipeline

    fake_api = pd.DataFrame({
        "data_iniSE": pd.date_range("2024-01-01", periods=10, freq="7D"),
        "SE": range(202401, 202411),
        "casos_est": np.random.randint(10, 200, 10).astype(float),
        "casos": np.random.randint(10, 200, 10),
        "p_rt1": np.random.uniform(0, 1, 10),
        "p_inc100k": np.random.uniform(0, 50, 10),
        "Localidade_id": [0] * 10,
        "nivel": [1] * 10,
        "id": range(10),
        "versao_modelo": ["v1"] * 10,
        "Rt": np.random.uniform(0.5, 1.5, 10),
        "pop": [500000] * 10,
        "tempmin": np.random.uniform(18, 28, 10),
        "umidmax": np.random.uniform(60, 90, 10),
        "receptivo": [1] * 10,
        "transmissao": [1] * 10,
        "nivel_inc": [1] * 10,
        "notif_accum_year": [1000] * 10,
        "tempmax": np.random.uniform(28, 36, 10),
        "tempmed": np.random.uniform(23, 32, 10),
        "umidmin": np.random.uniform(40, 70, 10),
        "umidmed": np.random.uniform(55, 80, 10),
    })
    out = normalize_for_pipeline(fake_api)
    required = {"data_inicio_SE", "casos", "tmin", "tmax", "umid", "chuva"}
    assert required.issubset(out.columns)
    assert out["chuva"].eq(0.0).all()
    assert (out["tmax"] >= out["tmin"]).all()
