"""
Diagnóstico + tuning de hiperparâmetros do ESN.

- Gera gráfico real vs predito em toda janela de teste
- Grid search leve sobre spectral_radius, leaking_rate, reservoir_size
- Métrica primária: MAE em escala de casos (pós expm1)
- Métrica secundária: correlação de Pearson (captura timing dos picos)
"""

import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reservoirpy.nodes import Reservoir, Ridge
from reservoirpy import set_seed

from esn_forecast import build_features, zscore_train, metrics

import warnings
warnings.filterwarnings("ignore")


def eval_esn(X_tr, y_tr, X_te, y_te_cases, units, sr, lr, ridge, seed=1):
    set_seed(seed)
    esn = Reservoir(units=units, sr=sr, lr=lr, seed=seed) >> Ridge(ridge=ridge)
    esn.fit(X_tr, y_tr, warmup=20)
    y_hat = np.clip(np.expm1(esn.run(X_te)).ravel(), 0, None)
    m = metrics(y_te_cases.ravel(), y_hat)
    # correlação de Pearson (captura alinhamento de picos)
    if np.std(y_hat) > 0 and np.std(y_te_cases) > 0:
        m["Pearson"] = float(np.corrcoef(y_hat, y_te_cases.ravel())[0, 1])
    else:
        m["Pearson"] = np.nan
    return m, y_hat


def grid_search(csv_path, horizon=4, test_weeks=78):
    df = build_features(pd.read_csv(csv_path, parse_dates=["data_inicio_SE"]))
    df["target"] = df["log_casos"].shift(-horizon)
    df = df.dropna().reset_index(drop=True)

    fcols = [
        "log_casos", "tmin", "tmax", "umid", "chuva",
        "tmin_lag2", "tmin_lag4", "tmin_lag8",
        "chuva_lag2", "chuva_lag4", "chuva_lag8",
        "umid_lag2", "umid_lag4", "umid_lag8",
        "sin52", "cos52",
    ]
    X = df[fcols].to_numpy()
    y = df["target"].to_numpy().reshape(-1, 1)
    split = len(df) - test_weeks
    X_tr, X_te = X[:split], X[split:]
    y_tr = y[:split]
    y_te_cases = np.expm1(y[split:])
    X_tr_z, X_te_z, *_ = zscore_train(X_tr, X_te)

    grid = {
        "units": [200, 500, 800],
        "sr": [0.7, 0.95, 1.05],
        "lr": [0.1, 0.3, 0.6],
        "ridge": [1e-5, 1e-4, 1e-3],
    }
    rows = []
    for u, s, l, r in itertools.product(*grid.values()):
        m, _ = eval_esn(X_tr_z, y_tr, X_te_z, y_te_cases, u, s, l, r)
        rows.append({"units": u, "sr": s, "lr": l, "ridge": r, **m})
    res = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    return res, df, split, X_tr_z, y_tr, X_te_z, y_te_cases


def plot_best(df, split, X_tr_z, y_tr, X_te_z, y_te_cases, best, out_path):
    m, y_hat = eval_esn(
        X_tr_z, y_tr, X_te_z, y_te_cases,
        int(best["units"]), float(best["sr"]),
        float(best["lr"]), float(best["ridge"]),
    )
    dates = df["data_inicio_SE"].iloc[split:].values
    # também avalia baseline sazonal t-52 e persistência
    log_hist = df["log_casos"].to_numpy()
    y_seas = np.expm1(log_hist[split - 52:len(log_hist) - 52])
    y_seas = np.concatenate([y_seas, np.full(len(y_te_cases) - len(y_seas), np.nan)])
    # Persistência correta: y_pred[t] = y_obs[t - 4] (sem wrap-around)
    log_h = df["log_casos"].to_numpy()
    y_pers = np.expm1(log_h[split - 4: split - 4 + len(y_te_cases)])

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))

    ax = axes[0]
    ax.plot(dates, y_te_cases.ravel(), "k-", lw=2, label="Casos reais")
    ax.plot(dates, y_hat, "C0-", lw=1.5, label=f"ESN (MAE={m['MAE']:.0f}, r={m['Pearson']:.2f})")
    ax.plot(dates, y_seas, "C3--", lw=1, alpha=0.7, label="Sazonal t-52")
    ax.plot(dates, y_pers, "C2:", lw=1, alpha=0.6, label="Persistência")
    ax.set_ylabel("Casos semanais")
    ax.set_title(
        f"Dengue forecasting — horizonte 4 semanas  "
        f"(ESN {int(best['units'])}u, sr={best['sr']}, lr={best['lr']})"
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # escala log para mostrar regime sem surto
    ax2 = axes[1]
    ax2.semilogy(dates, np.clip(y_te_cases.ravel(), 1, None), "k-", lw=2, label="Real")
    ax2.semilogy(dates, np.clip(y_hat, 1, None), "C0-", lw=1.5, label="ESN")
    ax2.set_ylabel("Casos (log)")
    ax2.set_xlabel("Data")
    ax2.legend(loc="upper left")
    ax2.grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    print(f"Gráfico salvo em {out_path}")
    return m, y_hat


if __name__ == "__main__":
    print("=== Grid search (81 combinações) ===\n")
    res, df, split, X_tr_z, y_tr, X_te_z, y_te_cases = grid_search(
        "synthetic_dengue_municipality.csv"
    )
    print("Top 10 configurações por MAE:")
    print(res.head(10).to_string(index=False))
    print("\nTop 5 por Pearson (detecção de picos):")
    print(res.sort_values("Pearson", ascending=False).head(5).to_string(index=False))

    best = res.iloc[0]
    print(f"\n=== Melhor config ===\n{best.to_dict()}")
    plot_best(df, split, X_tr_z, y_tr, X_te_z, y_te_cases, best,
              "forecast_plot.png")
