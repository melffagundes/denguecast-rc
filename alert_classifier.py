"""
Classificador binário de alerta de surto.

Em vez de thresholdar saída de regressão, prevê diretamente:
"haverá onset de surto nas próximas HORIZON semanas?" (sim/não)

Estratégia:
- Treino CONJUNTO em múltiplas cidades para compensar escassez de surtos
  por cidade individual (~1-3 eventos/cidade em 2 anos de teste)
- Features-chave: p_rt1 e Rt (InfoDengue) — sinal epidemiológico direto
- Avaliação com threshold calibrado por F1 médio
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from esn_forecast import build_features
from leadtime_final import WIN

import warnings
warnings.filterwarnings("ignore")

HORIZON = 4
GRACE = 8
MIN_APART = 12


# ---------------------------------------------------------------------------
# Labels e features
# ---------------------------------------------------------------------------

def make_surge_labels(df, horizon=HORIZON):
    """Cria label binário: 1 se há onset de surto nas próximas `horizon` semanas."""
    cases = df["casos"].values
    onsets = []
    last = -100
    for t in range(WIN, len(cases) - 3):
        ref = cases[max(0, t - WIN):t]
        thr = 2.5 * max(np.median(ref), 20)
        if all(cases[t + k] >= thr for k in range(3)) and (t - last) > MIN_APART:
            onsets.append(t)
            last = t

    labels = np.zeros(len(df), dtype=int)
    for o in onsets:
        for h in range(horizon + 1):
            idx = o - h
            if 0 <= idx < len(labels):
                labels[idx] = 1
    return labels, onsets


_BASE_FCOLS = [
    "log_casos", "log_casos_lag1", "log_casos_lag2", "log_casos_lag4",
    "casos_growth_4w", "casos_growth_2w",
    "tmin", "tmax", "umid",
    "tmin_lag2", "tmin_lag4",
    "umid_lag2", "umid_lag4",
    "Rt", "p_rt1", "nivel", "receptivo",
    "sin52", "cos52",
]
_EXTRA_FCOLS = ["tempmed", "umidmin", "umidmed"]


def make_alert_features(df_norm):
    """Constrói features para o classificador a partir do df normalizado."""
    df = build_features(df_norm.copy())

    df["casos_growth_4w"] = (df["log_casos"] - df["log_casos"].shift(4)).fillna(0)
    df["casos_growth_2w"] = (df["log_casos"] - df["log_casos"].shift(2)).fillna(0)
    for lag in [1, 2, 4]:
        df[f"log_casos_lag{lag}"] = df["log_casos"].shift(lag)

    for col in ["Rt", "p_rt1", "nivel", "receptivo", "p_inc100k"]:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].ffill().bfill().fillna(0)

    return df.dropna().reset_index(drop=True)


def get_fcols(df):
    base = [c for c in _BASE_FCOLS if c in df.columns]
    extras = [c for c in _EXTRA_FCOLS if c in df.columns]
    return base + extras


# ---------------------------------------------------------------------------
# Treino e avaliação
# ---------------------------------------------------------------------------

def train_joint_classifier(city_dfs, test_weeks=104, val_weeks=52):
    """Treina GBR calibrado em todas as cidades (exceto janela de teste).

    Separa também um conjunto de validação (últimas val_weeks do treino) para
    calibração do threshold, garantindo que o teste nunca seja visto durante
    a seleção do threshold.
    """
    X_tr_parts, y_tr_parts = [], []
    val_data  = {}
    test_data = {}

    for city_name, df_norm in city_dfs:
        df = make_alert_features(df_norm)
        labels, onsets_all = make_surge_labels(df)
        fcols = get_fcols(df)
        X = df[fcols].to_numpy(dtype=float)
        y = labels

        split = len(df) - test_weeks
        if split < 80:
            print(f"  ⚠ {city_name}: série curta demais para treino")
            continue

        val_start = max(0, split - val_weeks)

        # Treino: excluindo validação e teste
        X_tr_parts.append(X[:val_start])
        y_tr_parts.append(y[:val_start])

        val_data[city_name] = {
            "X_te": X[val_start:split], "y_te": y[val_start:split],
            "cases_te": df["casos"].values[val_start:split],
            "dates": df["data_inicio_SE"].values[val_start:split],
            "onsets_te": [o - val_start for o in onsets_all
                          if val_start <= o < split],
        }
        test_data[city_name] = {
            "df": df, "fcols": fcols, "split": split,
            "X_te": X[split:], "y_te": y[split:],
            "cases_te": df["casos"].values[split:],
            "dates": df["data_inicio_SE"].values[split:],
            "onsets_te": [o - split for o in onsets_all if o >= split],
        }

    X_tr = np.vstack(X_tr_parts)
    y_tr = np.concatenate(y_tr_parts)
    n_pos = int(y_tr.sum())
    n_tot = len(y_tr)
    print(f"  Treino conjunto: {n_tot} semanas, "
          f"{n_pos} positivos ({n_pos / n_tot * 100:.1f}%)")

    scaler = StandardScaler()
    X_tr_z = scaler.fit_transform(X_tr)

    base_clf = GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.04,
        subsample=0.8, max_features="sqrt",
        min_samples_leaf=2, random_state=1,
    )
    clf = CalibratedClassifierCV(base_clf, cv=3, method="isotonic")
    clf.fit(X_tr_z, y_tr)

    return clf, scaler, val_data, test_data


def _eval_with_threshold(clf, scaler, test_data, threshold):
    results = {}
    for city_name, td in test_data.items():
        X_te_z = scaler.transform(td["X_te"])
        probs = clf.predict_proba(X_te_z)[:, 1]
        preds = (probs >= threshold).astype(int)
        onsets_te = td["onsets_te"]

        # agrupa predições em alertas (evita alertas duplicados)
        alerts = []
        last = -10
        for t in range(len(preds)):
            if preds[t] == 1 and (t - last) > 4:
                alerts.append(t)
                last = t

        matched, fp_list = set(), []
        onset_leads = {}  # onset → lead mais antecipado
        for a in alerts:
            future = [o for o in onsets_te if a <= o <= a + GRACE]
            if future:
                nearest = min(future)
                matched.add(nearest)
                lead = nearest - a
                if nearest not in onset_leads or lead > onset_leads[nearest]:
                    onset_leads[nearest] = lead  # guarda maior antecipação
            else:
                concurrent = [o for o in onsets_te if a - 3 <= o < a]
                if concurrent:
                    matched.update(concurrent)
                else:
                    fp_list.append(a)

        fn_list = [o for o in onsets_te if o not in matched]
        # métricas baseadas em onsets únicos (evita recall > 1)
        tp = len(matched)                        # onsets capturados
        fp = len(fp_list)                        # alertas sem onset próximo
        fn = len(fn_list)                        # onsets não capturados
        n_alerts = len(alerts)
        prec = tp / n_alerts if n_alerts else 0  # fração de alertas úteis
        rec = tp / len(onsets_te) if onsets_te else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        leads = [v for v in onset_leads.values() if v >= 1]
        mean_lead = float(np.mean(leads)) if leads else 0.0

        results[city_name] = {
            "probs": probs, "preds": preds, "alerts": alerts,
            "tp": tp, "fp": fp, "fn": fn, "fp_list": fp_list,
            "precision": prec, "recall": rec, "f1": f1, "mean_lead": mean_lead,
            "onsets_te": onsets_te,
        }
    return results


def tune_threshold(clf, scaler, val_data):
    """Threshold que maximiza F1 médio no conjunto de VALIDAÇÃO (não no teste).

    Usa val_data (últimas 52 semanas do treino, nunca vistas no fit do
    classificador) para evitar contaminação do conjunto de teste.
    """
    best_f1, best_thr = -1.0, 0.35
    for thr in np.arange(0.10, 0.75, 0.05):
        results = _eval_with_threshold(clf, scaler, val_data, thr)
        # Ignora cidades sem surtos na validação (F1 indefinido)
        f1s = [r["f1"] for r in results.values() if r["onsets_te"]]
        avg_f1 = np.mean(f1s) if f1s else 0.0
        if avg_f1 > best_f1:
            best_f1, best_thr = avg_f1, float(thr)
    return best_thr, best_f1


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_alert_city(city_name, td, result, threshold, out_path):
    dates = td["dates"]
    cases = td["cases_te"]
    probs = result["probs"]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    ax = axes[0]
    ax.plot(dates, cases, "k-", lw=2, label="Casos reais")
    for i, a in enumerate(result["alerts"]):
        is_tp = a not in result["fp_list"]
        color = "darkgreen" if is_tp else "purple"
        marker = "v" if is_tp else "x"
        lbl = ("Alerta TP" if is_tp else "Falso alarme") if i == 0 else None
        ax.axvline(dates[a], color=color, alpha=0.6, lw=2, ls="--", label=lbl)
        ax.scatter(dates[a], cases[a], marker=marker, s=100, c=color,
                   edgecolors="black", linewidths=1, zorder=10)
    for j, o in enumerate(result["onsets_te"]):
        ax.axvline(dates[o], color="red", alpha=0.35, lw=1.5,
                   label="Onset real" if j == 0 else None)
    r = result
    ax.set_title(
        f"{city_name} — Classificador binário  |  "
        f"TP={r['tp']} FP={r['fp']} FN={r['fn']}  "
        f"F1={r['f1']:.2f}  lead={r['mean_lead']:.1f} sem",
        fontsize=11,
    )
    ax.set_ylabel("Casos semanais")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(dates, probs, "C2-", lw=1.6, label="P(surto nas próx. 4 sem)")
    ax2.axhline(threshold, color="orange", ls="--", lw=1.3,
                label=f"Threshold={threshold:.2f}")
    ax2.fill_between(dates, 0, probs, where=(probs >= threshold),
                     alpha=0.2, color="C2", label="Região de alerta")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Probabilidade")
    ax2.set_xlabel("Data")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def run_alert_classifier(city_dfs, out_dir="reports", test_weeks=104):
    """Pipeline completo: treina, calibra threshold, avalia, plota."""
    print("\n=== Classificador Binário de Alerta de Surto ===\n")
    os.makedirs(out_dir, exist_ok=True)

    print("[1/3] Treinando classificador conjunto (todas as cidades)...")
    clf, scaler, val_data, test_data = train_joint_classifier(city_dfs, test_weeks)

    print("[2/3] Calibrando threshold por F1 médio (conjunto de validação)...")
    best_thr, best_f1 = tune_threshold(clf, scaler, val_data)
    print(f"      Threshold ótimo: {best_thr:.2f}  →  F1 val={best_f1:.2f}")

    print("[3/3] Avaliando por cidade:")
    results = _eval_with_threshold(clf, scaler, test_data, best_thr)

    print(f"\n{'Cidade':<18}{'Alertas':<10}{'TP':<5}{'FP':<5}{'FN':<5}"
          f"{'Prec':<7}{'Recall':<8}{'F1':<7}{'Lead':<10}")
    print("-" * 75)

    for city_name, r in results.items():
        lead_str = f"{r['mean_lead']:.1f} sem" if r["tp"] else "—"
        print(f"{city_name:<18}{len(r['alerts']):<10}{r['tp']:<5}{r['fp']:<5}"
              f"{r['fn']:<5}{r['precision']:<7.2f}{r['recall']:<8.2f}"
              f"{r['f1']:<7.2f}{lead_str}")
        plot_alert_city(
            city_name, test_data[city_name], r, best_thr,
            f"{out_dir}/alert_clf_{city_name.replace(' ', '_').replace('/', '-')}.png",
        )

    avg_f1 = np.mean([r["f1"] for r in results.values()])
    avg_lead = np.mean([r["mean_lead"] for r in results.values()
                        if r["mean_lead"] > 0] or [0])

    print(f"\nF1 médio: {avg_f1:.2f}  |  Lead médio: {avg_lead:.1f} sem")
    if avg_f1 >= 0.5 and avg_lead >= 2:
        print("✓ VIÁVEL: classificador binário adequado para alerta operacional")
    elif avg_f1 >= 0.3:
        print("△ MARGINAL: melhor que regressão pura, adicionar mais cidades ao treino")
    else:
        print("✗ FRACO: eventos insuficientes; considerar ampliar para mais municípios")

    return clf, scaler, results, best_thr
