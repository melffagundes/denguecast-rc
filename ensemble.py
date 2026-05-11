"""
Ensemble simples ESN + Quantile Regression Forest, seguindo o padrão de
Riccio et al. (Sci. Reports 2024, com coautoria UNICEF) e Multi-model
approach (PMC 2024).

Em vez de Hypernetwork adaptativo (AFRN-HyperFlow), usamos ensemble
ponderado fixo onde cada componente captura aspecto diferente:
- ESN: dinâmica temporal não-linear, memória curta-média
- QRF: relação não-linear não-temporal, lags explícitos como features

Pesos validados em retrospectiva no train set (não no test, evita leakage).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from reservoirpy.nodes import Reservoir, Ridge
from reservoirpy import set_seed

from esn_forecast import build_features, zscore_train, metrics

import warnings
warnings.filterwarnings("ignore")


def fit_esn(X_train_z, y_train, units=800, sr=0.95, lr=0.6, ridge=1e-3, seed=1):
    set_seed(seed)
    esn = Reservoir(units=units, sr=sr, lr=lr, seed=seed) >> Ridge(ridge=ridge)
    esn.fit(X_train_z, y_train, warmup=20)
    return esn


def fit_gbr(X_train, y_train, n_estimators=200, max_depth=4):
    """Gradient Boosting treinado nas features brutas (não normalizadas).

    GBR usa árvores de decisão — divisões binárias são invariantes à escala,
    portanto normalização não afeta o resultado (ao contrário do ESN, que
    depende de álgebra linear e exige z-score).
    """
    gbr = GradientBoostingRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=0.05, random_state=1,
    )
    gbr.fit(X_train, y_train.ravel())
    return gbr


def find_optimal_weights(y_pred_a, y_pred_b, y_true, grid=21):
    """Busca peso w* tal que w*A + (1-w)*B minimiza MSE em y_true."""
    weights = np.linspace(0, 1, grid)
    mses = []
    for w in weights:
        y_ens = w * y_pred_a + (1 - w) * y_pred_b
        mses.append(np.mean((y_ens - y_true) ** 2))
    best_idx = int(np.argmin(mses))
    return weights[best_idx], mses[best_idx]


def run_ensemble_experiment(csv_path, horizon=4, test_weeks=104):
    df = build_features(pd.read_csv(csv_path, parse_dates=["data_inicio_SE"]))
    df["target"] = df["log_casos"].shift(-horizon)
    df = df.dropna().reset_index(drop=True)

    fcols = ["log_casos", "tmin", "tmax", "umid", "chuva",
             "tmin_lag2", "tmin_lag4", "tmin_lag8",
             "chuva_lag2", "chuva_lag4", "chuva_lag8",
             "umid_lag2", "umid_lag4", "umid_lag8",
             "sin52", "cos52"]
    X = df[fcols].to_numpy()
    y = df["target"].to_numpy().reshape(-1, 1)
    split = len(df) - test_weeks
    X_tr, X_te = X[:split], X[split:]
    y_tr = y[:split]
    y_te = y[split:]
    X_tr_z, X_te_z, *_ = zscore_train(X_tr, X_te)

    print("=== Ensemble ESN + GBR (Riccio 2024 style) ===\n")

    # Componente 1: ESN
    print("[1/3] Treinando ESN...")
    esn = fit_esn(X_tr_z, y_tr)
    yp_esn_tr = np.asarray(esn.run(X_tr_z)).ravel()
    yp_esn_te = np.asarray(esn.run(X_te_z)).ravel()

    # Componente 2: Gradient Boosting nas mesmas features
    print("[2/3] Treinando GBR...")
    gbr = fit_gbr(X_tr, y_tr)
    yp_gbr_tr = gbr.predict(X_tr)
    yp_gbr_te = gbr.predict(X_te)

    # Peso ótimo via holdout temporal (últimas val_weeks do treino).
    # Modelos auxiliares treinados em X_t nunca viram X_v, eliminando leakage.
    print("[3/3] Otimizando peso via holdout temporal (últimas 52 sem)...")
    val_weeks = min(52, len(X_tr) // 5)
    t_end = len(X_tr) - val_weeks
    X_t, X_v = X_tr[:t_end], X_tr[t_end:]
    y_t, y_v = y_tr[:t_end], y_tr[t_end:]
    X_t_z, X_v_z, *_ = zscore_train(X_t, X_v)

    esn_val = fit_esn(X_t_z, y_t)
    gbr_val = fit_gbr(X_t, y_t)
    yp_esn_v = np.asarray(esn_val.run(X_v_z)).ravel()
    yp_gbr_v = gbr_val.predict(X_v)
    w_star, _ = find_optimal_weights(yp_esn_v, yp_gbr_v, y_v.ravel())
    w_star = float(np.clip(w_star, 0.2, 0.8))
    print(f"  Peso ótimo ESN: {w_star:.2f} | GBR: {1-w_star:.2f}")
    print(f"  (clipped a [0.2, 0.8] para forçar diversificação)\n")

    # Predições no teste
    y_pred_ens = w_star * yp_esn_te + (1 - w_star) * yp_gbr_te
    y_te_cases = np.expm1(y_te.ravel())

    # Métricas comparativas
    print("Comparação de modelos no teste (em casos absolutos):\n")
    print(f"{'Modelo':<25}{'MAE':<10}{'MAPE%':<10}{'Pearson':<10}")
    print("-" * 55)

    results = {}
    for name, y_pred_log in [
        ("ESN puro", yp_esn_te),
        ("GBR puro", yp_gbr_te),
        (f"Ensemble (ESN={w_star:.0%})", y_pred_ens),
    ]:
        y_pred_cases = np.clip(np.expm1(y_pred_log), 0, None)
        m = metrics(y_te_cases, y_pred_cases)
        if np.std(y_pred_cases) > 0:
            m["Pearson"] = float(np.corrcoef(y_pred_cases, y_te_cases)[0, 1])
        else:
            m["Pearson"] = np.nan
        print(f"{name:<25}{m['MAE']:<10.0f}{m['MAPE%']:<10.1f}{m['Pearson']:<10.2f}")
        results[name] = {"y_pred": y_pred_cases, "metrics": m}

    # Plot comparativo
    dates = df["data_inicio_SE"].iloc[split:].values
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(dates, y_te_cases, "k-", lw=2.2, label="Casos reais")
    ax.plot(dates, results["ESN puro"]["y_pred"], "C0--", lw=1.3, alpha=0.65,
            label=f"ESN ({results['ESN puro']['metrics']['MAE']:.0f} MAE)")
    ax.plot(dates, results["GBR puro"]["y_pred"], "C1--", lw=1.3, alpha=0.65,
            label=f"GBR ({results['GBR puro']['metrics']['MAE']:.0f} MAE)")
    ens_name = f"Ensemble (ESN={w_star:.0%})"
    ax.plot(dates, results[ens_name]["y_pred"], "C2-", lw=2.2,
            label=f"Ensemble ({results[ens_name]['metrics']['MAE']:.0f} MAE)")
    ax.set_ylabel("Casos semanais")
    ax.set_xlabel("Data")
    ax.set_title("Ensemble ESN + GBR: cada componente compensa erro do outro",
                 fontsize=12)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("ensemble_comparison.png",
                dpi=120, bbox_inches="tight")
    plt.close()
    print("\n  ✓ ensemble_comparison.png salvo")

    return results, w_star


if __name__ == "__main__":
    run_ensemble_experiment(
        "synthetic_dengue_municipality.csv",
        horizon=4, test_weeks=104,
    )
