"""
Explicabilidade do DengueCast-RC via SHAP.

Aborda o desafio de explicar predições de Echo State Networks (ESN), que não
são naturalmente interpretáveis pelo SHAP TreeExplainer. Usamos KernelExplainer
com wrapper que trata o ESN como caixa-preta, abordagem padrão para modelos
não-tree-based (Lundberg & Lee 2017).

LIMITAÇÃO METODOLÓGICA IMPORTANTE (a ser documentada também na proposta UNICEF):

ESNs são modelos RECORRENTES com estado interno (reservoir state) que depende
da história completa da série. SHAP (KernelExplainer) perturba uma amostra
isoladamente e mede o efeito na predição, o que assume implicitamente que
amostras são independentes. Em ESN isto NÃO é verdade: cada predição depende
do estado, que depende de TODA a história anterior.

Isso significa que os valores SHAP que computamos aproximam o ESN como um
regressor sem memória. A consequência prática:
  - SHAP captura corretamente a importância de features QUE ESTÃO no input
    da semana corrente (incluindo lags pré-computados como tmin_lag4)
  - SHAP SUBESTIMA a importância de dependências de longo prazo capturadas
    apenas pelo estado do reservoir
  - O sanity check via permutation importance tem o mesmo problema

Para explicação rigorosa em modelos recorrentes, ver:
  - Schlegel et al. (2019) "Towards a Rigorous Evaluation of XAI Methods on
    Time Series" (ICCV Workshop)
  - Crabbé & van der Schaar (2021) "Explaining Time Series Predictions with
    Dynamic Masks" (ICML 2021)

Para o DengueCast-RC, o trade-off é aceitável porque:
  1. Já injetamos lags explícitos como features (tmin_lag2, lag4, lag8 etc.),
     então a maior parte da memória relevante está no input, não no estado
  2. O objetivo da explicação é AUDITABILIDADE para gestores municipais —
     "que variáveis correlacionam com este alerta?", não inferência causal
  3. A complexidade de TIME-shap ou Dynamic Masks não justifica o custo no MVP

Saídas:
- Importância GLOBAL de features (SHAP summary_plot)
- Waterfall de uma predição específica (explicação local)
- Sanity check via permutation importance (sklearn)

Uso:
    from explainability import explain_global, explain_local
    explain_global(esn, X_train_z, X_test_z, feature_names, out_dir)
    explain_local(esn, X_test_z[42], feature_names, out_dir)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.inspection import permutation_importance


def esn_predict_wrapper(esn, normalizer_mu, normalizer_sd):
    """
    Cria uma função f(X) que SHAP pode chamar.
    SHAP trabalha em escala original; o ESN espera escala z-score.
    Esta função aplica z-score por dentro e retorna predição em log-casos.
    """
    def predict(X):
        # X chega como array (n_samples, n_features) em escala original
        X_z = (X - normalizer_mu) / (normalizer_sd + 1e-8)
        # ESN espera (T, F); SHAP envia samples independentes
        # Tratamos cada amostra como passo único — aceito porque ESN tem warmup
        out = esn.run(X_z)
        return np.asarray(out).ravel()
    return predict


def explain_global(esn, X_train, X_test, feature_names, out_dir,
                   mu=None, sd=None, n_background=50, n_explain=100):
    """
    Importância global das features via SHAP KernelExplainer.

    Args:
        esn: Echo State Network treinado
        X_train: dados de treino em escala normalizada (z-score)
        X_test: dados de teste em escala normalizada
        feature_names: lista de nomes das features
        out_dir: diretório para salvar gráficos
        mu, sd: parâmetros de z-score do treino (para reverter se necessário)
        n_background: tamanho do conjunto de referência SHAP (kmeans)
        n_explain: número de amostras de teste a explicar
    """
    os.makedirs(out_dir, exist_ok=True)

    print("  ℹ NOTA METODOLÓGICA: SHAP em ESN trata cada amostra como"
          " independente,")
    print("    subestimando dependências capturadas pelo estado do reservoir.")
    print("    Lags explícitos (tmin_lag4 etc.) compensam parcialmente isso.")
    print("    Detalhes na docstring do módulo.\n")

    # Wrapper: SHAP envia dados na mesma escala que recebeu
    # Aqui passamos X já normalizado, então o wrapper só roda o ESN
    def f(X):
        out = esn.run(X)
        return np.asarray(out).ravel()

    # Background set: amostragem por k-means para eficiência
    print(f"  Construindo background set ({n_background} amostras via k-means)...")
    background = shap.sample(X_train, n_background, random_state=1)

    # KernelExplainer: tratamento black-box, funciona com qualquer modelo
    print(f"  Treinando KernelExplainer...")
    explainer = shap.KernelExplainer(f, background)

    # Explicar n_explain amostras do teste
    print(f"  Computando SHAP values para {n_explain} amostras de teste...")
    n_explain = min(n_explain, len(X_test))
    shap_values = explainer.shap_values(X_test[:n_explain], nsamples=100)

    # Plot 1: Summary (importância global + direção)
    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X_test[:n_explain],
        feature_names=feature_names, show=False,
    )
    plt.title("DengueCast-RC: importância das features (SHAP)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "shap_summary.png"),
                dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✓ shap_summary.png salvo")

    # Plot 2: Bar chart (importância média absoluta)
    fig = plt.figure(figsize=(9, 6))
    shap.summary_plot(
        shap_values, X_test[:n_explain],
        feature_names=feature_names, plot_type="bar", show=False,
    )
    plt.title("Importância média das features (|SHAP|)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "shap_importance_bar.png"),
                dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✓ shap_importance_bar.png salvo")

    return shap_values, explainer


def explain_local(explainer, x_sample, feature_names, out_dir, sample_idx=0):
    """
    Explicação local de uma predição específica via waterfall plot.

    Útil para um agente comunitário ou gestor entender POR QUE
    o modelo alertou em uma semana específica.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Computa SHAP value para esta amostra
    print(f"  Computando explicação local para amostra {sample_idx}...")
    sv = explainer.shap_values(x_sample.reshape(1, -1), nsamples=200)
    sv = np.asarray(sv).ravel()

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.asarray(base_value).ravel()[0])

    prediction = base_value + sv.sum()

    # Waterfall manual — mais robusto que shap.plots.waterfall em SHAP 0.51
    order = np.argsort(np.abs(sv))[::-1]
    sv_sorted = sv[order]
    names_sorted = [feature_names[i] for i in order]
    values_sorted = x_sample[order]

    fig, ax = plt.subplots(figsize=(10, max(5, len(feature_names) * 0.3)))
    colors = ["#c81d25" if v > 0 else "#1f4878" for v in sv_sorted]
    y_pos = np.arange(len(sv_sorted))[::-1]
    ax.barh(y_pos, sv_sorted, color=colors, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{n} = {v:+.2f}" for n, v in zip(names_sorted, values_sorted)],
                       fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Contribuição SHAP para log(casos+1)")
    ax.set_title(
        f"Por que o modelo previu {np.expm1(prediction):.0f} casos?\n"
        f"Baseline: {np.expm1(base_value):.0f} | "
        f"Predição: {np.expm1(prediction):.0f}",
        fontsize=11,
    )
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"shap_local_sample{sample_idx}.png"),
                dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✓ shap_local_sample{sample_idx}.png salvo")

    return sv, base_value, prediction


def permutation_sanity_check(esn, X_test, y_test, feature_names, out_dir,
                             n_repeats=10):
    """
    Sanity check: importância via permutation (sklearn).
    Se SHAP e permutation discordam muito, há um problema.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Custom scorer — simples MSE
    def score_esn(X, y_true):
        y_pred = np.asarray(esn.run(X)).ravel()
        y_true = y_true.ravel()
        return -np.mean((y_pred - y_true) ** 2)  # maior = melhor

    print(f"  Computando permutation importance ({n_repeats} repetições)...")
    rng = np.random.default_rng(42)
    base_score = score_esn(X_test, y_test)
    importances = np.zeros((X_test.shape[1], n_repeats))

    for j in range(X_test.shape[1]):
        for r in range(n_repeats):
            X_perm = X_test.copy()
            rng.shuffle(X_perm[:, j])
            score_perm = score_esn(X_perm, y_test)
            importances[j, r] = base_score - score_perm

    means = importances.mean(axis=1)
    stds = importances.std(axis=1)

    order = np.argsort(means)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = np.arange(len(means))[::-1]
    ax.barh(y_pos, means[order], xerr=stds[order],
            color="#1f4878", alpha=0.8, ecolor="black", capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in order], fontsize=9)
    ax.set_xlabel("Queda no score com permutação (maior = mais importante)")
    ax.set_title("Permutation importance (sanity check do SHAP)", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "permutation_importance.png"),
                dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✓ permutation_importance.png salvo")

    return means, stds


if __name__ == "__main__":
    # Demo: roda explicação completa em dados sintéticos
    import pandas as pd
    from reservoirpy.nodes import Reservoir, Ridge
    from reservoirpy import set_seed
    from esn_forecast import build_features, zscore_train

    print("=== Demo de explicabilidade SHAP em dados sintéticos ===\n")

    df = build_features(pd.read_csv(
        "synthetic_dengue_municipality.csv",
        parse_dates=["data_inicio_SE"],
    ))
    horizon = 4
    df["target"] = df["log_casos"].shift(-horizon)
    df = df.dropna().reset_index(drop=True)

    fcols = ["log_casos", "tmin", "tmax", "umid", "chuva",
             "tmin_lag2", "tmin_lag4", "tmin_lag8",
             "chuva_lag2", "chuva_lag4", "chuva_lag8",
             "umid_lag2", "umid_lag4", "umid_lag8",
             "sin52", "cos52"]
    X = df[fcols].to_numpy()
    y = df["target"].to_numpy().reshape(-1, 1)
    split = len(df) - 104
    X_tr, X_te = X[:split], X[split:]
    y_tr = y[:split]
    X_tr_z, X_te_z, mu, sd = zscore_train(X_tr, X_te)

    set_seed(1)
    esn = Reservoir(units=300, sr=0.95, lr=0.6, seed=1) >> Ridge(ridge=1e-3)
    esn.fit(X_tr_z, y_tr, warmup=20)

    out_dir = "explainability_outputs"

    print("\n[1/3] Importância global via SHAP:")
    shap_values, explainer = explain_global(
        esn, X_tr_z, X_te_z, fcols, out_dir,
        n_background=30, n_explain=40,
    )

    print("\n[2/3] Explicação local em pico de surto:")
    # Escolhe amostra próxima do pico (semana ~55 do teste)
    explain_local(explainer, X_te_z[55], fcols, out_dir, sample_idx=55)

    print("\n[3/3] Sanity check via permutation importance:")
    permutation_sanity_check(esn, X_te_z, y[split:], fcols, out_dir)

    print("\n✓ Demo concluído. Veja explainability_outputs/")
