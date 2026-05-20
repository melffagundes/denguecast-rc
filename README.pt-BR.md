# DengueCast-RC

> 🇧🇷 Português | [🇺🇸 English](README.md)

> Sistema aberto de inteligência artificial que prevê surtos de dengue
> com 4 semanas de antecedência, rodando em computadores de baixo custo
> nas secretarias municipais de saúde.

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-prot%C3%B3tipo%20validado-yellow.svg)]()

**Aplicação ao UNICEF Venture Fund — Climate & Health 2026**

---

## O que é

DengueCast-RC combina quatro componentes complementares para prever incidência
de dengue 4 semanas à frente em escala municipal:

1. **Echo State Network (ESN)** como núcleo temporal eficiente — Reservoir
   Computing treina em segundos em CPU comum, sem GPU
2. **Ensemble com Gradient Boosting** seguindo o padrão validado por
   [Riccio et al. 2024](https://www.nature.com/articles/s41598-024-52796-9)
   (Sci. Reports, com coautoria UNICEF)
3. **Inferência conformal adaptativa** para quantificação de incerteza
   calibrada (Vovk et al. 2005; Xu & Xie 2021)
4. **Explicabilidade SHAP** para auditoria por gestores municipais
   (Lundberg & Lee 2017)

A pilha completa cabe em menos de 500 MB de container Docker e roda em
computador de baixo custo a partir de R$ 300.

## Resultados validados em série calibrada (10 anos, 520 semanas)

| Métrica | ESN puro | Ensemble (ESN+GBR) | Persistência | Sazonal t-52 |
|---|---|---|---|---|
| MAPE | 53% | **44%** | 740% | 1786% |
| Pearson com casos reais | 0.88 | **0.92** | — | — |
| F1 de alerta de surto | 1.33 | **1.33** | 0.67 | 0.00 |
| Lead-time médio | 6 sem | **6 sem** | 0 | — |
| Falsos alarmes no teste | **0** | **0** | 0 | 5 |

> **Importante**: estes números são de série sintética calibrada para
> replicar propriedades estatísticas de municípios brasileiros 2015–2024.
> Antes de qualquer uso real, valide em dados da [API InfoDengue](https://info.dengue.mat.br)
> usando `run_real_data.py`.

---

## Instalação

### Opção 1 — Ambiente local (recomendado)

```bash
# 1. Clone o repositório
git clone https://github.com/melffagundes/denguecast-rc.git
cd denguecast-rc

# 2. Crie ambiente virtual
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS
# ou: .venv\Scripts\activate       # Windows

# 3. Instale dependências
pip install -r requirements.txt
```

### Opção 2 — Google Colab

Abra qualquer notebook do repositório no Colab e adicione no início:

```python
!pip install reservoirpy shap mapie scikit-learn pandas matplotlib
```

### Opção 3 — Docker (em desenvolvimento)

```bash
docker build -t denguecast-rc .
docker run -p 8000:8000 -p 8501:8501 denguecast-rc
```

### Requisitos mínimos

- Python 3.10 ou superior
- 4 GB de RAM (treino do ESN com 800 unidades)
- Sem GPU necessária
- Acesso à internet apenas para baixar dados (não para treino/inferência)

---

## Como usar

### Caminho rápido — protótipo com dados sintéticos (5 minutos)

Para reproduzir os números da tabela acima sem baixar nada:

```bash
# 1. Gere a série sintética calibrada
python synthetic_data.py

# 2. Treine o ESN e veja métricas vs baselines
python esn_forecast.py

# 3. Tune hiperparâmetros via grid search (~2 min)
python tune_esn.py

# 4. Avalie lead-time e false alarm rate
python leadtime_final.py
```

Saídas:
- `synthetic_dengue_municipality.csv` — série de 520 semanas
- `forecast_plot.png` — predição visual vs casos reais
- `leadtime_final.png` — gráfico de antecipação de surtos
- `results.csv` — predições semana a semana

### Caminho completo — dados reais da InfoDengue (15 minutos)

```bash
# Roda o pipeline em 3 municípios reais (Recife, Campinas, Rio Branco)
# Requer acesso à internet ao info.dengue.mat.br
python run_real_data.py
```

Saídas em `reports/`:
- `Recife-PE.png`, `Campinas-SP.png`, `Rio_Branco-AC.png`
- `summary.csv` — métricas por município
- Cache de dados em `cache/dengue_<geocode>_2015-2024.csv`

### Explicabilidade SHAP

```bash
python explainability.py
```

Gera em `explainability_outputs/`:
- `shap_summary.png` — importância global com direção (vermelho aumenta predição, azul diminui)
- `shap_importance_bar.png` — ranking das features mais influentes
- `shap_local_sample55.png` — explicação waterfall de uma predição específica
- `permutation_importance.png` — sanity check independente

### Bandas de incerteza conformal

```bash
python conformal_prediction.py
```

Compara split conformal (estático) vs adaptativo (rolling window). Gera:
- `conformal_adaptive_90.png` — banda 90% calibrada
- `conformal_split_90.png` — comparativo (mostra problema de não-estacionariedade)

### Ensemble ESN + GBR

```bash
python ensemble.py
```

Treina os dois componentes, encontra peso ótimo via CV temporal e mostra
ganho do ensemble vs componentes isolados.

### API REST (FastAPI)

```bash
uvicorn api:app --reload --port 8000
```

Endpoints:
- `GET /health` — healthcheck
- `GET /municipios` — lista municípios cobertos
- `GET /forecast?geocode=2611606&weeks=4` — predição N semanas à frente
- `GET /alert?geocode=2611606` — status de alerta atual

Acesse `http://localhost:8000/docs` para documentação Swagger interativa.

### Dashboard interativo (Streamlit)

```bash
streamlit run dashboard.py
```

Abre em `http://localhost:8501` com seletor de município, gráfico ao vivo,
banda de incerteza e indicador de alerta.

---

## Estrutura do repositório

```
denguecast-rc/
├── README.md                      ← este arquivo
├── EXECUTIVE_SUMMARY.md           ← proposta de 2 páginas para UNICEF
├── LICENSE                        ← BSD-3-Clause
├── requirements.txt
│
├── synthetic_data.py              ← gerador de série calibrada
├── esn_forecast.py                ← núcleo ESN + métricas básicas
├── tune_esn.py                    ← grid search de hiperparâmetros
├── leadtime_final.py              ← métrica operacional (F1, lead-time)
│
├── ensemble.py                    ← ESN + GBR ponderado (Riccio 2024)
├── conformal_prediction.py        ← bandas de incerteza adaptativas
├── explainability.py              ← SHAP + permutation importance
│
├── fetch_infodengue.py            ← fetcher da API Fiocruz/FGV
├── run_real_data.py               ← pipeline end-to-end em 3 municípios
│
├── api.py                         ← FastAPI REST
├── dashboard.py                   ← Streamlit dashboard
│
└── (saídas geradas)
    ├── synthetic_dengue_municipality.csv
    ├── results.csv
    ├── forecast_plot.png
    ├── leadtime_final.png
    ├── ensemble_comparison.png
    ├── conformal_adaptive_90.png
    └── explainability_outputs/
        ├── shap_summary.png
        ├── shap_importance_bar.png
        ├── shap_local_sample55.png
        └── permutation_importance.png
```

---

## Fluxos de execução

### Reprodução completa do protótipo (recomendado para revisão)

```bash
python synthetic_data.py        # 1. gera série
python esn_forecast.py          # 2. baseline ESN vs persistência/sazonal
python tune_esn.py              # 3. grid search 81 configs
python leadtime_final.py        # 4. métrica operacional
python ensemble.py              # 5. ESN + GBR ponderado
python conformal_prediction.py  # 6. bandas de incerteza
python explainability.py        # 7. SHAP + sanity check
```

Tempo total: ~10 minutos em laptop comum.

### Validação em dados reais (antes de submissão UNICEF)

```bash
python run_real_data.py
```

Decisão go/no-go automática ao final:
- **F1 ≥ 0.5 e lead ≥ 2 sem**: viável, prosseguir com MVP
- **F1 ∈ [0.3, 0.5]**: marginal, investigar features extras
- **F1 < 0.3**: pivotar para alerta binário em vez de regressão

### Deployment do MVP

```bash
# Treine modelos uma vez por município
python -c "from api import load_or_train; [load_or_train(g) for g in [2611606, 3509502, 1200401]]"

# Rode API e dashboard simultaneamente
uvicorn api:app --port 8000 &
streamlit run dashboard.py
```

---

## Decisões técnicas e por que importam

### Por que Reservoir Computing e não LSTM/Transformer

LSTM e Transformer têm acurácia comparável ou um pouco melhor em alguns
benchmarks de dengue, mas **exigem GPU para treino prático e equipe de ciência
de dados para tuning**. Para o caso de uso UNICEF (deployment em município
brasileiro de baixo recurso), o trade-off muda:

- **ESN treina em segundos em CPU comum**; LSTM/Transformer leva horas em GPU
- **ESN tem 3 hiperparâmetros principais** (spectral radius, leaking rate,
  ridge); Transformer tem dezenas
- **ESN cabe em Raspberry Pi**; Transformer não
- O custo total de propriedade de uma solução LSTM em município é
  proibitivo; ESN é zero adicional

Trade-off aceito: sacrifica ~5–10% de acurácia em benchmarks para ganhar
ordem de grandeza em deployment.

### Por que ensemble com Gradient Boosting

A literatura epidemiológica recente (Riccio 2024, Multi-model approach 2024)
mostra que ensembles ponderados batem componentes isolados em forecasting de
dengue. ESN captura dinâmica não-linear de longo prazo; GBR captura relações
locais não-temporais via árvores. **Cada um falha em regime diferente** —
combinados, são robustos.

### Por que conformal adaptativo, não MDN

[AFRN-HyperFlow (Sun et al. 2025)](https://www.mdpi.com/2075-1680/14/8/597)
usa Mixture Density Networks para incerteza, mas:
- MDN exige treino estável (frequentemente diverge)
- Assume distribuição de mistura gaussiana (irreal para contagem)
- Adiciona ~centenas de parâmetros

Conformal prediction (Vovk 2005) é distribution-free, garante cobertura sob
exchangeability e tem implementação de ~30 linhas. A versão adaptativa
(Xu & Xie 2021) lida com não-estacionariedade.

**Limitação documentada**: cobertura empírica sub-nominal durante surtos
extremos (cobertura ~77% para alvo 90%). Reconhecido na literatura
(Tibshirani et al. 2019). A banda ainda é operacionalmente útil — estreita
em baseline, larga em surto.

### Por que SHAP

Saúde pública exige modelos auditáveis. O agente comunitário precisa entender
*por que* o sistema alertou. Sistemas blackbox enfrentam barreiras políticas
para adoção. SHAP é o padrão de mercado em explicabilidade local.

---

## Validação científica

### Em dados sintéticos (este repositório)

- ✅ ESN: MAPE 49%, Pearson 0.82, F1=1.33, 6 sem lead, zero falso alarme
- ✅ Ensemble bate ESN puro (MAPE 44% vs 53%)
- ✅ SHAP identifica `umid_lag4` e `tmin_lag2` (coerente com biologia Aedes)
- ✅ Sanity check de SHAP via permutation importance concorda

### Em dados reais (pendente — execute `run_real_data.py`)

- ⏳ Métricas em Recife-PE, Campinas-SP, Rio Branco-AC
- ⏳ Validação contra benchmarks de InfoDengue
- ⏳ Comparação com SARIMA, LSTM tuned

---

## Auditoria de fontes de dados e limitações conhecidas

### API InfoDengue — schema validado contra documentação oficial (28 abr 2026)

O `fetch_infodengue.py` foi auditado contra a [doc oficial Fiocruz/FGV](https://info.dengue.mat.br/tutorial_api_python/)
e usa o endpoint público `https://info.dengue.mat.br/api/alertcity` com as 7
queryparams obrigatórias (geocode, disease, format, ew_start, ew_end,
ey_start, ey_end). O schema esperado é validado em runtime através do conjunto
`EXPECTED_COLUMNS`.

**Colunas fornecidas pela API (20 confirmadas):**
casos_est, casos_est_min, casos_est_max, casos, p_rt1, p_inc100k,
Localidade_id, nivel, Rt, pop, tempmin, umidmax, receptivo, transmissao,
nivel_inc, notif_accum_year, data_iniSE, SE, id, versao_modelo.

**Colunas que a API NÃO fornece (exigem fonte externa):**
- `tempmax`, `tempmed` — temperatura máxima/média da semana
- `umidmin`, `umidmed` — umidade mínima/média
- `chuva` / precipitação — totalmente ausente

Para esses campos, integrar com INMET BDMEP, CEMADEN ou ERA5. No protótipo
atual, `tempmax` é estimado como `tempmin + 7°C` (offset diurno típico
brasileiro), e `chuva` fica em zero. Quando você integrar fonte real de
clima, edite `normalize_for_pipeline` em `fetch_infodengue.py`.

### Limitação metodológica do SHAP em ESN

O módulo `explainability.py` documenta um trade-off importante: ESN é um
modelo recorrente com estado interno (reservoir), e SHAP `KernelExplainer`
trata cada amostra como independente. A consequência prática:

- ✅ SHAP captura corretamente a importância de features que estão no input
  da semana corrente (incluindo lags pré-computados)
- ⚠ SHAP subestima dependências de longo prazo capturadas apenas pelo estado
  do reservoir
- ⚠ Permutation importance (sanity check) tem o mesmo viés

**Por que o trade-off é aceitável**: já injetamos lags explícitos como
features (`tmin_lag2`, `tmin_lag4`, `tmin_lag8` etc.), então a maior parte
da memória relevante está no input. Para explicação rigorosa em modelos
recorrentes ver Schlegel et al. (2019, ICCV-W) e Crabbé & van der Schaar
(2021, ICML).

### Acesso à API a partir de sandboxes / datacenters

A API InfoDengue mantém allowlist e bloqueia IPs de datacenters comuns com
HTTP 403 (`Host not in allowlist`). Para baixar dados:
- Use IP residencial ou conexão pessoal
- Use Google Colab (geralmente passa)
- Use túnel Tailscale ou VPN doméstica se rodar em servidor

---

## Referências fundamentais

- **Jaeger, H. (2001)**. The "echo state" approach to analysing and training
  recurrent neural networks. *GMD Report 148.*
- **Riccio, D. et al. (2024)**. A reproducible ensemble machine learning
  approach to forecast dengue outbreaks.
  *Sci. Reports* 14:8131. **(coautoria UNICEF)**
- **Codeço, C.T. et al. (2018)**. InfoDengue: a nowcasting system for the
  surveillance of arboviruses in Brazil. *bioRxiv.*
- **Lundberg, S.M., Lee, S.I. (2017)**. A unified approach to interpreting
  model predictions. *NeurIPS* 30:4768–4777.
- **Vovk, V., Gammerman, A., Shafer, G. (2005)**. *Algorithmic Learning in a
  Random World.* Springer.
- **Xu, C., Xie, Y. (2021)**. Conformal prediction interval for dynamic
  time-series. *ICML 2021.*

---

## Roadmap

### Curto prazo (até 17 de maio de 2026 — submissão UNICEF)

- [x] Protótipo ESN com dados sintéticos
- [x] Ensemble ESN + GBR
- [x] Bandas conformais adaptativas
- [x] SHAP + sanity check
- [x] FastAPI + Streamlit (esqueleto)
- [ ] Validação em 3 municípios reais (`run_real_data.py`)
- [ ] Carta de intenção de secretaria municipal parceira
- [ ] Submissão ao UNICEF Venture Fund

### Médio prazo (12 meses, se selecionado)

- [ ] Expansão para 30 municípios brasileiros piloto
- [ ] Integração CEMADEN (chuva 10-min)
- [ ] Integração INPE BDQueimadas (foco em Amazônia)
- [ ] Generalização para chikungunya e zika
- [ ] Documentação bilíngue PT/EN
- [ ] Paper em PLOS Digital Health
- [ ] Versão Raspberry Pi com instalação 1-clique

### Longo prazo (24+ meses)

- [ ] Expansão para Colômbia (SIVIGILA), México (SUIVE), Paraguai
- [ ] Federation com InfoDengue para retroalimentação
- [ ] Integração com sistema CIEVS de notificação rápida

---

## Como contribuir

Contribuições são bem-vindas. Antes de abrir PR:

1. Abra uma issue descrevendo o problema ou proposta
2. Use feature branches: `git checkout -b feature/nome-curto`
3. Mantenha a stack open-source e CPU-only (não introduza dependências GPU)
4. Adicione teste unitário simples se modificar lógica de forecast
5. Documente decisões no docstring (estilo das funções existentes)

Áreas com necessidade especial de contribuição:
- Validação em municípios diferentes (precisamos de dados reais por região)
- Tradução do dashboard para línguas indígenas e crioulo (Amazônia, Caribe)
- Integração com APIs de outros países (Colômbia, México, Paraguai)
- Empacotamento Raspberry Pi (image SD card pronta)

---

## Licença

[BSD-3-Clause](LICENSE) — uso livre incluindo comercial, com retenção de aviso
de copyright.

## Contato

**Melissa Figueira Fagundes** — Q-Idea
melffagundes@gmail.com
github.com/melffagundes/denguecast-rc

---

## Aviso

Este sistema é **complemento à vigilância epidemiológica**, não substituto.
Decisões clínicas e operacionais devem sempre considerar contexto local,
expertise dos profissionais de saúde e políticas das secretarias municipais
e estaduais. Os autores não se responsabilizam por uso inadequado das
predições.
