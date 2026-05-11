# QUICKSTART — DengueCast-RC em 5 minutos

> Para revisores que querem reproduzir os números da proposta UNICEF
> sem ler o README inteiro.

## TL;DR

```bash
git clone https://github.com/melffagundes/denguecast-rc.git
cd denguecast-rc
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python synthetic_data.py && python esn_forecast.py
```

Se o último comando imprimir métricas similares à tabela abaixo, está tudo
funcionando. Tempo total: ~3 minutos em laptop comum.

## Métricas esperadas

```
=== Dengue RC Forecasting — horizonte: 4 semanas ===

Série: 516 semanas (2015-01-05 → 2024-11-18)

--- Baselines ---
Persistência:    {'MAE': 1018, 'MAPE%': 740.0}
Sazonal (t-52):  {'MAE': 2768, 'MAPE%': 1786.0}
Média histórica: {'MAE': 2076, 'MAPE%': 1042.0}

--- ESN ---
ESN reservoir 300u: {'MAE': 905, 'MAPE%': 49.0, 'Pearson': 0.82}
```

## Reprodução completa em 7 passos (~10 min)

```bash
python synthetic_data.py        # 1. série de 520 semanas
python esn_forecast.py          # 2. ESN baseline
python tune_esn.py              # 3. grid search 81 configs (~2 min)
python leadtime_final.py        # 4. F1 e lead-time (alerta operacional)
python ensemble.py              # 5. ESN + GBR ponderado
python conformal_prediction.py  # 6. bandas de incerteza adaptativas
python explainability.py        # 7. SHAP + permutation importance
```

## Saídas a inspecionar

| Arquivo | O que mostra |
|---|---|
| `forecast_plot.png` | Predição ESN vs casos reais |
| `leadtime_final.png` | 4 alertas verdadeiros, 0 falsos, 6 sem antecipação |
| `ensemble_comparison.png` | Ensemble bate ESN puro (MAPE 44% vs 53%) |
| `conformal_adaptive_90.png` | Banda de incerteza calibrada |
| `explainability_outputs/shap_importance_bar.png` | Top: umid_lag4, tmin_lag2 |
| `explainability_outputs/shap_local_sample55.png` | Por que o modelo previu X casos |

## Validação em dados reais (15 min, requer internet)

```bash
python run_real_data.py
```

Baixa 10 anos da API InfoDengue para Recife, Campinas e Rio Branco.
Veredicto go/no-go automático ao final.

## API + Dashboard

```bash
# Terminal 1
uvicorn api:app --port 8000

# Terminal 2
streamlit run dashboard.py
```

API: http://localhost:8000/docs
Dashboard: http://localhost:8501

## Problemas comuns

**ImportError reservoirpy**: `pip install --upgrade reservoirpy==0.4.1`

**HTTP 403 ao baixar InfoDengue**: VPN ou IP de datacenter pode estar
bloqueado. Use IP residencial ou Google Colab.

**SHAP demora muito**: reduza `n_explain` em `explainability.py` (linha
com `n_explain=40`).

**Out of memory**: reduza `units=300` em `esn_forecast.py` para `units=200`.

## Onde está cada coisa

- **Proposta UNICEF**: `EXECUTIVE_SUMMARY.md`
- **Detalhes técnicos**: `README.md`
- **Código de cada componente**: `*.py` na raiz
- **Resultados de exemplo**: `*.png` na raiz e em `explainability_outputs/`

## Contato

melffagundes@gmail.com — Melissa Figueira Fagundes, Q-Idea
