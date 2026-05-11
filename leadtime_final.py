"""
Lead-time FINAL — com métricas de valor operacional completo.

Para ser útil a uma secretaria, um sistema precisa:
1. Antecipar surtos reais (alta sensibilidade)
2. Não alarmar falsamente (alta especificidade)
3. Ter lead-time útil (≥ 2 semanas para mobilizar brigadas)

Métricas:
- Lead-time (sem): em quantas semanas antes do onset real o modelo alertou
- Taxa de falsos alarmes: alertas emitidos sem surto real em seguida (%)
- F1 de alerta: precision × recall balanceados
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reservoirpy.nodes import Reservoir, Ridge
from reservoirpy import set_seed

from esn_forecast import build_features, zscore_train

import warnings
warnings.filterwarnings("ignore")

FACTOR = 2.5
WIN = 20
N_CONSEC = 3
GRACE = 8  # semanas após alerta para considerar "surto veio" (verdadeiro positivo)


def local_threshold(series, t):
    if t < WIN:
        return np.inf
    ref = series[t - WIN:t]
    return FACTOR * max(np.median(ref), 20)


def alert_weeks(y_alert_series, y_true):
    """Retorna lista de semanas em que foi emitido alerta (cruzou limiar por N_CONSEC)."""
    alerts = []
    last = -100
    for t in range(WIN, len(y_alert_series) - N_CONSEC):
        thr = local_threshold(y_true, t)
        if all(y_alert_series[t + k] >= thr for k in range(N_CONSEC)) and (t - last) > N_CONSEC:
            alerts.append(t)
            last = t
    return alerts


def evaluate_alerts(y_pred, y_true, onsets):
    """
    Para cada alerta emitido, verifica se é TP (surto real nas próximas GRACE sem)
    ou FP. Para cada onset real, verifica se houve alerta prévio (TP ou FN).
    """
    alerts = alert_weeks(y_pred, y_true)

    tp_leads = []      # leads dos alertas que antecederam surtos
    fp_alerts = []     # alertas sem surto nas próximas GRACE semanas
    matched_onsets = set()

    for a in alerts:
        # há onset real dentro de [a, a+GRACE]?
        future_onsets = [o for o in onsets if a <= o <= a + GRACE]
        if future_onsets:
            nearest = min(future_onsets)
            tp_leads.append(nearest - a)
            matched_onsets.add(nearest)
        else:
            # também aceita se alerta coincide com onset já em curso (até 3 sem)
            concurrent = [o for o in onsets if a - 3 <= o < a]
            if concurrent:
                tp_leads.append(0)
                matched_onsets.update(concurrent)
            else:
                fp_alerts.append(a)

    missed_onsets = [o for o in onsets if o not in matched_onsets]

    n_alerts = len(alerts)
    tp = len(tp_leads)
    fp = len(fp_alerts)
    fn = len(missed_onsets)
    precision = tp / n_alerts if n_alerts else 0
    recall = tp / len(onsets) if onsets else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    mean_lead = np.mean([L for L in tp_leads if L >= 1]) if tp_leads else 0

    return {
        "alerts": alerts, "tp_leads": tp_leads, "fp": fp_alerts,
        "missed": missed_onsets,
        "n_alerts": n_alerts, "tp": tp, "fp_count": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "mean_lead": mean_lead,
    }


def find_onsets(y_true):
    onsets = []
    last = -100
    for t in range(WIN, len(y_true) - N_CONSEC):
        thr = local_threshold(y_true, t)
        if all(y_true[t + k] >= thr for k in range(N_CONSEC)) and (t - last) > 12:
            onsets.append(t)
            last = t
    return onsets


def run(csv_path, horizon=4, test_weeks=104):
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
    y_te_cases = np.expm1(y[split:]).ravel()
    X_tr_z, X_te_z, *_ = zscore_train(X_tr, X_te)

    set_seed(1)
    esn = Reservoir(units=800, sr=0.95, lr=0.6, seed=1) >> Ridge(ridge=1e-3)
    esn.fit(X_tr_z, y_tr, warmup=20)
    y_pred_esn = np.clip(np.expm1(esn.run(X_te_z)).ravel(), 0, None)

    log_series = df["log_casos"].to_numpy()
    # Persistência correta: y_pred[t] = y_obs[t - horizon] (sem wrap-around)
    y_pers = np.expm1(log_series[split - horizon: split - horizon + test_weeks])
    y_seas = np.expm1(log_series[split - 52:split - 52 + test_weeks])
    if len(y_seas) < test_weeks:
        y_seas = np.concatenate([y_seas, np.full(test_weeks - len(y_seas), y_seas[-1])])

    print(f"=== Avaliação operacional completa — horizonte {horizon} sem ===\n")
    onsets = find_onsets(y_te_cases)
    print(f"Teste: {test_weeks} semanas | surtos reais (onsets): {len(onsets)}\n")

    print(f"{'Método':<18}{'Alertas':<10}{'TP':<5}{'FP':<5}{'FN':<5}"
          f"{'Prec':<7}{'Recall':<8}{'F1':<7}{'Lead':<8}")
    print("-" * 75)

    all_results = {}
    for name, y_pred in [("ESN (h=4)", y_pred_esn),
                         ("Persistência", y_pers),
                         ("Sazonal t-52", y_seas)]:
        r = evaluate_alerts(y_pred, y_te_cases, onsets)
        all_results[name] = r
        lead_str = f"{r['mean_lead']:.1f} sem" if r['tp'] else "—"
        print(f"{name:<18}{r['n_alerts']:<10}{r['tp']:<5}{r['fp_count']:<5}"
              f"{r['fn']:<5}{r['precision']:<7.2f}{r['recall']:<8.2f}"
              f"{r['f1']:<7.2f}{lead_str:<8}")

    # plot final
    dates = df["data_inicio_SE"].iloc[split:].values
    thr_series = [local_threshold(y_te_cases, t) if t >= WIN else np.nan
                  for t in range(test_weeks)]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(dates, y_te_cases, "k-", lw=2.2, label="Casos reais", zorder=5)
    ax.plot(dates, y_pred_esn, "C0-", lw=1.6, alpha=0.88, label=f"ESN (h={horizon})")
    ax.plot(dates, thr_series, "--", color="orange", lw=1.2, alpha=0.85,
            label="Limiar local")

    r_esn = all_results["ESN (h=4)"]
    for i, a in enumerate(r_esn["alerts"]):
        is_tp = a not in r_esn["fp"]
        color = "darkgreen" if is_tp else "purple"
        marker = "v" if is_tp else "x"
        label = "Alerta verdadeiro" if (is_tp and i == 0) else \
                ("Falso alarme" if (not is_tp and i == 0) else None)
        ax.scatter(dates[a], y_pred_esn[a] * 1.15, marker=marker, s=150,
                   c=color, label=label, zorder=10, edgecolors="black",
                   linewidths=1)

    for o in onsets:
        ax.axvline(dates[o], color="red", alpha=0.35, lw=1.5)

    ax.set_ylabel("Casos semanais", fontsize=11)
    ax.set_title(
        f"ESN — alertas precoces de surto (TP={r_esn['tp']}, FP={r_esn['fp_count']}, "
        f"FN={r_esn['fn']}, F1={r_esn['f1']:.2f}, lead médio={r_esn['mean_lead']:.1f}sem)",
        fontsize=12,
    )
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("leadtime_final.png", dpi=110, bbox_inches="tight")
    print("\nGráfico final salvo em leadtime_final.png")


if __name__ == "__main__":
    run("synthetic_dengue_municipality.csv",
        horizon=4, test_weeks=104)
