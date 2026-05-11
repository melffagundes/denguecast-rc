"""
Pipeline Echo State Network (ESN) para forecasting de dengue semanal.

Fluxo:
1. Carrega série (casos + clima)
2. Pré-processa (log1p para casos, z-score para clima)
3. Treina ESN com sliding window multi-step
4. Avalia em holdout (últimas ~78 semanas ~ 1.5 anos)
5. Compara contra baselines: persistência, sazonal naive (t-52), média histórica

Horizonte de previsão default: 4 semanas à frente (alinhado com janela de
mobilização de secretarias municipais de saúde).
"""

import numpy as np
import pandas as pd
from reservoirpy.nodes import Reservoir, Ridge
from reservoirpy import set_seed


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria features temporais e lags climáticos."""
    out = df.copy()
    out["log_casos"] = np.log1p(out["casos"])
    for lag in [2, 4, 8]:
        out[f"tmin_lag{lag}"] = out["tmin"].shift(lag)
        out[f"chuva_lag{lag}"] = out["chuva"].shift(lag)
        out[f"umid_lag{lag}"] = out["umid"].shift(lag)
    # colunas extras da API real (tempmax, umidmin, umidmed, tempmed)
    for col in ["tempmed", "umidmin", "umidmed"]:
        if col in out.columns:
            out[col] = out[col].ffill().bfill()
    week = out["data_inicio_SE"].dt.isocalendar().week.astype(int)
    out["sin52"] = np.sin(2 * np.pi * week / 52)
    out["cos52"] = np.cos(2 * np.pi * week / 52)
    return out.dropna().reset_index(drop=True)


def zscore_train(x_train, x_test):
    """Z-score com parâmetros do train apenas (evita leakage)."""
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0) + 1e-8
    return (x_train - mu) / sd, (x_test - mu) / sd, mu, sd


def train_esn_forecast(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    units: int = 300,
    sr: float = 0.9,
    lr: float = 0.3,
    ridge: float = 1e-4,
    seed: int = 1,
):
    """Treina ESN e retorna predições in-sample + out-of-sample."""
    set_seed(seed)
    reservoir = Reservoir(units=units, sr=sr, lr=lr, seed=seed)
    readout = Ridge(ridge=ridge)
    esn = reservoir >> readout
    esn.fit(X_train, y_train, warmup=20)
    y_pred_train = esn.run(X_train)
    y_pred_test = esn.run(X_test)
    return y_pred_train, y_pred_test, esn


def baseline_persistence(log_history_full, test_start_idx, horizon, test_weeks):
    """Persistência: casos(t+h) = casos(t).

    Usa o histórico completo (treino + teste) para que os primeiros `horizon`
    pontos do teste usem valores reais do treino, sem wrap-around.
    """
    start = test_start_idx - horizon
    return np.expm1(log_history_full[start: start + test_weeks])


def baseline_seasonal(y_history_full, test_start_idx, horizon):
    """Sazonal naive: casos(t+h) = casos(t+h-52)."""
    # devolve os valores de 52 semanas antes
    preds = []
    for i in range(test_start_idx, len(y_history_full)):
        preds.append(y_history_full[i - 52])
    return np.array(preds)


def metrics(y_true, y_pred):
    """Retorna MAE, RMSE, MAPE (em escala original)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    yt, yp = y_true[mask], y_pred[mask]
    mae = np.mean(np.abs(yt - yp))
    rmse = np.sqrt(np.mean((yt - yp) ** 2))
    # MAPE robusto (ignora zeros)
    nz = yt > 5
    mape = np.mean(np.abs((yt[nz] - yp[nz]) / yt[nz])) * 100 if nz.any() else np.nan
    return {"MAE": mae, "RMSE": rmse, "MAPE%": mape}


def run_experiment(csv_path: str, horizon: int = 4, test_weeks: int = 78):
    """Executa pipeline completo."""
    print(f"=== Dengue RC Forecasting — horizonte: {horizon} semanas ===\n")
    df = pd.read_csv(csv_path, parse_dates=["data_inicio_SE"])
    df = build_features(df)
    print(f"Série: {len(df)} semanas ({df['data_inicio_SE'].min().date()}"
          f" → {df['data_inicio_SE'].max().date()})")

    # target: log_casos(t+horizon)
    df["target"] = df["log_casos"].shift(-horizon)
    df = df.dropna().reset_index(drop=True)

    # features de entrada
    feature_cols = [
        "log_casos", "tmin", "tmax", "umid", "chuva",
        "tmin_lag2", "tmin_lag4", "tmin_lag8",
        "chuva_lag2", "chuva_lag4", "chuva_lag8",
        "umid_lag2", "umid_lag4", "umid_lag8",
        "sin52", "cos52",
    ]
    X = df[feature_cols].to_numpy()
    y = df["target"].to_numpy().reshape(-1, 1)
    y_orig_casos = df["casos"].to_numpy()

    # split temporal (crítico: NUNCA shuffle)
    split = len(df) - test_weeks
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # z-score fits apenas no train
    X_train_z, X_test_z, mu, sd = zscore_train(X_train, X_test)

    # --- ESN ---
    y_pred_tr, y_pred_te, esn = train_esn_forecast(
        X_train_z, y_train, X_test_z, y_test,
        units=300, sr=0.9, lr=0.3, ridge=1e-4,
    )

    # reverte log1p para métricas em casos absolutos
    y_test_cases = np.expm1(y_test)
    y_pred_cases = np.expm1(y_pred_te)
    y_pred_cases = np.clip(y_pred_cases, 0, None)

    print("\n--- Baselines ---")
    # persistência correta: y_pred[t] = y_obs[t - horizon] (usa fim do treino)
    log_hist = df["log_casos"].to_numpy()
    y_pers = baseline_persistence(log_hist, split, horizon, test_weeks)
    print(f"Persistência: {metrics(y_test_cases, y_pers)}")

    # sazonal naive (t-52)
    log_hist = df["log_casos"].to_numpy()
    y_seasonal = np.expm1(log_hist[split - 52:len(log_hist) - 52])[:test_weeks]
    if len(y_seasonal) < test_weeks:
        y_seasonal = np.concatenate([y_seasonal, np.full(test_weeks - len(y_seasonal), np.nan)])
    print(f"Sazonal (t-52): {metrics(y_test_cases, y_seasonal)}")

    # média histórica
    y_mean = np.full_like(y_test_cases, y_orig_casos[:split].mean())
    print(f"Média histórica: {metrics(y_test_cases, y_mean)}")

    print("\n--- ESN ---")
    print(f"ESN reservoir 300u: {metrics(y_test_cases, y_pred_cases)}")

    # exporta resultados para dashboard
    results = pd.DataFrame({
        "data_inicio_SE": df["data_inicio_SE"].iloc[split:].values,
        "casos_real": y_test_cases.ravel(),
        "casos_pred_esn": y_pred_cases.ravel(),
        "casos_pred_persist": y_pers,
        "casos_pred_seasonal": y_seasonal,
    })
    results.to_csv("results.csv", index=False)
    print(f"\nResultados salvos em results.csv ({len(results)} linhas)")
    return results, esn


if __name__ == "__main__":
    results, _ = run_experiment(
        "synthetic_dengue_municipality.csv",
        horizon=4, test_weeks=78,
    )
    print("\nPrimeiras previsões vs realidade:")
    print(results.head(10).round(1))
