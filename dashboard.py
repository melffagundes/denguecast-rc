"""
DengueCast-RC — Dashboard Streamlit.

Executar:
    # Terminal 1:
    uvicorn api:app --port 8000
    # Terminal 2:
    streamlit run dashboard.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from datetime import datetime

from fetch_infodengue import MUNICIPIOS

YEAR_START = 2015
YEAR_END = datetime.now().year

API_URL     = os.environ.get("DENGUECAST_API_URL", "http://localhost:8000")
API_TIMEOUT = int(os.environ.get("DENGUECAST_API_TIMEOUT", "60"))

st.set_page_config(
    page_title="DengueCast-RC",
    page_icon="🦟",
    layout="wide",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configurações")
    geocode = st.selectbox(
        "Município",
        options=list(MUNICIPIOS.keys()),
        format_func=lambda g: MUNICIPIOS[g],
    )
    horizon = st.slider("Horizonte de predição (semanas)", 1, 4, 4)
    coverage = st.select_slider(
        "Cobertura da banda de incerteza",
        options=[0.80, 0.90, 0.95],
        value=0.90,
        format_func=lambda x: f"{int(x*100)}%",
    )
    st.markdown("---")
    st.markdown("**Período do gráfico**")
    filter_year = st.selectbox(
        "Filtrar por ano",
        options=["Todos"] + list(range(YEAR_END, YEAR_START - 1, -1)),
        index=0,
    )
    hist_years = st.slider("Ou mostrar últimos N anos", 1, 10, 2,
                           disabled=(filter_year != "Todos"))
    show_climate = st.checkbox("Mostrar temperatura mínima", value=True)
    show_rt = st.checkbox("Mostrar R(t) e p_rt1", value=True)
    alpha = 1 - coverage

    st.markdown("---")
    api_status = st.empty()
    st.caption(
        "**Fonte**: InfoDengue Fiocruz/FGV  \n"
        "**Modelo**: Ensemble ESN + GBR  \n"
        "**Alerta**: Classificador binário  \n"
        f"**API**: `{API_URL}`  \n"
        f"**Geocode**: `{geocode}`"
    )


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def call_api(endpoint, params=None):
    try:
        r = requests.get(f"{API_URL}{endpoint}", params=params, timeout=API_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ API offline. Inicie com: `uvicorn api:app --port 8000`")
        st.stop()
    except requests.exceptions.Timeout:
        st.error(f"⏱ API demorou mais de {API_TIMEOUT}s. Aguarde e recarregue.")
        st.stop()
    except requests.exceptions.HTTPError as e:
        detail = ""
        try:
            detail = e.response.json().get("detail", "")
        except Exception:
            pass
        st.error(f"API erro {e.response.status_code}: {detail}")
        st.stop()


def nivel_color(n):
    return {1: "rgba(0,180,0,0.12)", 2: "rgba(255,200,0,0.18)",
            3: "rgba(255,120,0,0.22)", 4: "rgba(220,0,0,0.22)"}.get(int(n), "rgba(0,0,0,0)")


# ── Busca dados ───────────────────────────────────────────────────────────────
api_status.info("⏳ Buscando dados...")
forecast_data = call_api("/forecast", {"geocode": geocode, "weeks": horizon, "alpha": alpha})
alert_data    = call_api("/alert", {"geocode": geocode})
explain_data  = call_api(f"/forecast/{geocode}/explain")

# Probabilidade binária (opcional)
surge_data = None
try:
    surge_data = call_api("/alert/surge_prob", {"geocode": geocode})
except Exception:
    pass

api_status.success("✓ Dados atualizados")

# Histórico do cache local
hist_df = None
cache_path = f"cache/dengue_{geocode}_{YEAR_START}-{YEAR_END}.csv"
# fallback para cache do ano anterior se ainda não retreinou
if not os.path.exists(cache_path):
    cache_path = f"cache/dengue_{geocode}_{YEAR_START}-{YEAR_END - 1}.csv"
try:
    raw = pd.read_csv(cache_path, parse_dates=["data_iniSE"])
    raw = raw.sort_values("data_iniSE").reset_index(drop=True)
    if filter_year != "Todos":
        raw = raw[raw["data_iniSE"].dt.year == int(filter_year)]
    else:
        cutoff = pd.Timestamp.now() - pd.DateOffset(years=hist_years)
        raw = raw[raw["data_iniSE"] >= cutoff]
    hist_df = raw
except FileNotFoundError:
    pass

# ── Cabeçalho ─────────────────────────────────────────────────────────────────
st.title("🦟 DengueCast-RC")
st.caption(
    "Predição precoce de surtos de dengue · Reservoir Computing open-source (BSD-3) · "
    "UNICEF Venture Fund 2026"
)

# ── Métricas principais ───────────────────────────────────────────────────────
forecasts  = forecast_data["forecast"]
last_pred  = forecasts[-1]
last_cases = forecast_data["last_weekly_cases"]
thr        = forecast_data["alert_threshold_local"]
sev        = alert_data["severity"]
model_type = alert_data.get("model_type", "esn_only")

sev_icon  = {"alto": "🔴", "moderado": "🟡", "baixo": "🟢"}.get(sev, "⚪")
model_label = "Ensemble ESN+GBR" if model_type == "ensemble" else "ESN simples"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Casos última semana", f"{last_cases:,}")
c2.metric(
    f"Predição +{horizon} sem",
    f"{last_pred['predicted_cases']:.0f}",
    delta=f"{last_pred['predicted_cases'] - last_cases:+.0f}",
    delta_color="inverse",
)
c3.metric("Limiar local de alerta", f"{thr:.0f}",
          help="2.5× mediana das últimas 20 semanas, piso 20 casos")

if surge_data:
    prob_pct = surge_data["surge_probability_4w"] * 100
    c4.metric(
        "P(surto em 4 sem)",
        f"{prob_pct:.1f}%",
        delta=surge_data["severity"],
        delta_color="off",
        help="Classificador binário GBR calibrado, treinado em múltiplas cidades",
    )
else:
    c4.metric("P(surto em 4 sem)", "—", help="Execute run_real_data.py para habilitar")

c5.metric("Modelo", model_label)

# ── Banners de alerta ─────────────────────────────────────────────────────────
col_reg, col_clf = st.columns(2)
with col_reg:
    if alert_data["alert"]:
        fn = st.error if sev == "alto" else st.warning
        fn(f"{sev_icon} **Regressão**: {alert_data['message']}")
    else:
        st.success(f"✅ **Regressão**: {alert_data['message']}")

with col_clf:
    if surge_data:
        bc_sev = surge_data["severity"]
        bc_icon = {"alto": "🔴", "moderado": "🟡", "baixo": "🟢"}.get(bc_sev, "⚪")
        if surge_data["binary_alert"]:
            fn = st.error if bc_sev == "alto" else st.warning
            fn(f"{bc_icon} **Classificador binário**: {surge_data['message']}")
        else:
            st.success(f"✅ **Classificador binário**: {surge_data['message']}")
    else:
        st.info("ℹ️ Classificador binário indisponível para este município")

# ── Gráfico principal ─────────────────────────────────────────────────────────
st.markdown("### Histórico + predição + clima")

n_rows = 2 if show_rt and hist_df is not None else 1
row_heights = [0.65, 0.35] if n_rows == 2 else [1.0]
specs = [[{"secondary_y": show_climate}]] + ([[{"secondary_y": False}]] if n_rows == 2 else [])

fig = make_subplots(
    rows=n_rows, cols=1,
    shared_xaxes=True,
    row_heights=row_heights,
    vertical_spacing=0.06,
    specs=specs,
)

# ── Painel superior: casos + clima ────────────────────────────────────────────
if hist_df is not None and len(hist_df) > 0:
    # Faixas de nível de alerta InfoDengue como fundo
    if "nivel" in hist_df.columns:
        prev_n, prev_d = None, hist_df["data_iniSE"].iloc[0]
        for _, row in hist_df.iterrows():
            n = int(row["nivel"]) if pd.notna(row["nivel"]) else 1
            if n != prev_n:
                if prev_n is not None and prev_n > 1:
                    fig.add_vrect(
                        x0=prev_d, x1=row["data_iniSE"],
                        fillcolor=nivel_color(prev_n),
                        line_width=0, row=1, col=1,
                    )
                prev_n, prev_d = n, row["data_iniSE"]

    # Casos observados
    casos_col = "casos_est" if "casos_est" in hist_df.columns else "casos"
    fig.add_trace(go.Scatter(
        x=hist_df["data_iniSE"], y=hist_df[casos_col],
        name="Casos (estimados)",
        line=dict(color="#e0e0e0", width=2),
        hovertemplate="%{x|%d/%m/%Y}<br>Casos: %{y:,.0f}<extra></extra>",
    ), row=1, col=1, secondary_y=False)

    # Temperatura mínima (eixo secundário)
    if show_climate and "tempmin" in hist_df.columns:
        fig.add_trace(go.Scatter(
            x=hist_df["data_iniSE"], y=hist_df["tempmin"],
            name="Temp. mín (°C)",
            line=dict(color="rgba(255,160,60,0.7)", width=1.5, dash="dot"),
            hovertemplate="%{x|%d/%m/%Y}<br>Tmin: %{y:.1f}°C<extra></extra>",
        ), row=1, col=1, secondary_y=True)

# Banda conformal
pred_dates  = [pd.Timestamp(f["date_target"]) for f in forecasts]
pred_values = [f["predicted_cases"] for f in forecasts]
lower_vals  = [f["lower_bound"] for f in forecasts]
upper_vals  = [f["upper_bound"] for f in forecasts]

if hist_df is not None and len(hist_df) > 0:
    anchor_date  = hist_df["data_iniSE"].iloc[-1]
    anchor_cases = float(hist_df[casos_col].iloc[-1])
    b_dates  = [anchor_date] + pred_dates
    b_vals   = [anchor_cases] + pred_values
    b_lower  = [anchor_cases] + lower_vals
    b_upper  = [anchor_cases] + upper_vals
else:
    b_dates, b_vals, b_lower, b_upper = pred_dates, pred_values, lower_vals, upper_vals

fig.add_trace(go.Scatter(
    x=b_dates + b_dates[::-1],
    y=b_upper + b_lower[::-1],
    fill="toself",
    fillcolor="rgba(100,180,255,0.22)",
    line=dict(color="rgba(100,180,255,0.45)", width=1),
    name=f"Banda {int(coverage*100)}% conformal",
    hoverinfo="skip",
), row=1, col=1, secondary_y=False)

fig.add_trace(go.Scatter(
    x=b_dates, y=b_vals,
    mode="lines+markers",
    name=f"Predição Ensemble (+{horizon} sem)",
    line=dict(color="#64b4ff", width=2.5, dash="dash"),
    marker=dict(size=7, color="#64b4ff", line=dict(color="white", width=1.5)),
    hovertemplate="%{x|%d/%m/%Y}<br>Predição: %{y:,.0f}<extra></extra>",
), row=1, col=1, secondary_y=False)

# Limiar de alerta
fig.add_hline(
    y=thr, line_dash="dot", line_color="orange",
    annotation_text=f"Limiar ({thr:.0f})",
    annotation_position="top right",
    row=1, col=1,
)

fig.update_yaxes(title_text="Casos semanais", row=1, col=1, secondary_y=False)
if show_climate and hist_df is not None:
    fig.update_yaxes(title_text="Tmin (°C)", row=1, col=1, secondary_y=True,
                     showgrid=False)

# ── Painel inferior: R(t) e p_rt1 ─────────────────────────────────────────────
if show_rt and hist_df is not None and n_rows == 2:
    if "Rt" in hist_df.columns:
        fig.add_trace(go.Scatter(
            x=hist_df["data_iniSE"], y=hist_df["Rt"],
            name="R(t)",
            line=dict(color="#a78bfa", width=2),
            hovertemplate="%{x|%d/%m/%Y}<br>R(t): %{y:.2f}<extra></extra>",
        ), row=2, col=1)
        fig.add_hline(y=1.0, line_dash="dash", line_color="rgba(255,100,100,0.6)",
                      annotation_text="R=1", row=2, col=1)

    if "p_rt1" in hist_df.columns:
        fig.add_trace(go.Scatter(
            x=hist_df["data_iniSE"], y=hist_df["p_rt1"],
            name="P(R>1)",
            line=dict(color="#34d399", width=1.5, dash="dot"),
            hovertemplate="%{x|%d/%m/%Y}<br>P(R>1): %{y:.2f}<extra></extra>",
        ), row=2, col=1)
        fig.add_hline(y=0.75, line_dash="dot", line_color="rgba(255,200,0,0.5)",
                      row=2, col=1)

    fig.update_yaxes(title_text="R(t) / P(R>1)", row=2, col=1, range=[0, 3])
    fig.update_xaxes(title_text="Data", row=2, col=1)

fig.update_layout(
    height=580 if n_rows == 2 else 420,
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
    margin=dict(t=40, b=20),
)
st.plotly_chart(fig, width="stretch")

# ── Linha 2: Importância de features + tabela de predições ───────────────────
st.markdown("### Diagnóstico do modelo")
c_imp, c_tab = st.columns([3, 2])

with c_imp:
    st.markdown("#### Top features")
    imp_items = explain_data["feature_importance"][:10]
    imp_df = pd.DataFrame(imp_items)
    fig_imp = go.Figure(go.Bar(
        x=imp_df["importance"][::-1],
        y=imp_df["feature"][::-1],
        orientation="h",
        marker=dict(
            color=imp_df["importance"][::-1],
            colorscale="Blues",
            showscale=False,
        ),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig_imp.update_layout(
        xaxis_title="Correlação |Pearson| com target",
        height=320,
        margin=dict(l=10, r=20, t=10, b=40),
    )
    st.plotly_chart(fig_imp, width="stretch")

with c_tab:
    st.markdown("#### Predições semana a semana")
    df_disp = pd.DataFrame(forecasts)
    df_disp["date_target"] = pd.to_datetime(df_disp["date_target"]).dt.strftime("%d/%m/%Y")
    df_disp = df_disp.rename(columns={
        "week_ahead": "Semana",
        "date_target": "Data alvo",
        "predicted_cases": "Predição",
        "lower_bound": "IC inferior",
        "upper_bound": "IC superior",
    })
    df_disp["vs limiar"] = df_disp["Predição"].apply(
        lambda x: "⚠️ acima" if x >= thr else "✅ abaixo"
    )
    st.dataframe(df_disp[["Semana","Data alvo","Predição","IC inferior","IC superior","vs limiar"]],
                 hide_index=True, use_container_width=True)

    if surge_data:
        st.markdown("#### Probabilidade de surto")
        prob = surge_data["surge_probability_4w"]
        bar_color = "#ef4444" if prob >= 0.6 else "#f59e0b" if prob >= surge_data["threshold"] else "#22c55e"
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 28}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, surge_data["threshold"]*100], "color": "rgba(34,197,94,0.2)"},
                    {"range": [surge_data["threshold"]*100, 60], "color": "rgba(245,158,11,0.2)"},
                    {"range": [60, 100], "color": "rgba(239,68,68,0.2)"},
                ],
                "threshold": {
                    "line": {"color": "orange", "width": 3},
                    "thickness": 0.8,
                    "value": surge_data["threshold"] * 100,
                },
            },
            title={"text": "P(surto 4 sem)", "font": {"size": 14}},
        ))
        fig_gauge.update_layout(height=200, margin=dict(t=30, b=0, l=20, r=20))
        st.plotly_chart(fig_gauge, width="stretch")

# ── Contexto clínico (dados brutos) ──────────────────────────────────────────
if hist_df is not None:
    with st.expander("📊 Dados epidemiológicos recentes (últimas 8 semanas)"):
        cols_show = ["data_iniSE", "casos_est", "casos", "Rt", "p_rt1",
                     "nivel", "receptivo", "tempmin", "tempmax", "umidmax"]
        cols_avail = [c for c in cols_show if c in hist_df.columns]
        disp = hist_df[cols_avail].tail(8).copy()
        disp["data_iniSE"] = disp["data_iniSE"].dt.strftime("%d/%m/%Y")
        st.dataframe(disp.rename(columns={"data_iniSE": "Semana"}),
                     hide_index=True, use_container_width=True)

# ── Rodapé ────────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("ℹ️ Sobre o DengueCast-RC"):
    st.markdown(f"""
    **Modelo atual**: `{model_label}` | **Geocode**: `{geocode}`

    **Componentes**:
    - **ESN** (Echo State Network, Reservoir Computing): captura dinâmica temporal não-linear
    - **GBR** (Gradient Boosting): relações não-lineares entre lags climáticos e casos
    - **Ensemble**: peso ótimo encontrado via holdout temporal (sem data leakage)
    - **Banda conformal**: garantia estatística de cobertura (Vovk et al. 2005)
    - **Classificador binário**: GBR calibrado treinado em múltiplas cidades para alerta de surto

    **Faixas de cor no gráfico** (nivel InfoDengue):
    🟢 Verde (nível 1) · 🟡 Amarelo (2) · 🟠 Laranja (3) · 🔴 Vermelho (4)

    **Licença**: BSD-3 · [github.com/melffagundes/denguecast-rc](https://github.com/melffagundes/denguecast-rc)
    """)
