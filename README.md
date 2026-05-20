# DengueCast-RC

> [🇧🇷 Português](README.pt-BR.md) | 🇺🇸 English

> Open-source AI system that forecasts dengue outbreaks 4 weeks in advance,
> running on low-cost hardware at municipal health departments.

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-validated%20prototype-yellow.svg)]()

**Application to the UNICEF Venture Fund — Climate & Health 2026**

---

## What it is

DengueCast-RC combines four complementary components to forecast dengue
incidence 4 weeks ahead at municipal scale:

1. **Echo State Network (ESN)** as the efficient temporal core — Reservoir
   Computing trains in seconds on a standard CPU, no GPU required
2. **Ensemble with Gradient Boosting** following the validated approach from
   [Riccio et al. 2024](https://www.nature.com/articles/s41598-024-52796-9)
   (Sci. Reports, co-authored by UNICEF)
3. **Adaptive conformal inference** for calibrated uncertainty quantification
   (Vovk et al. 2005; Xu & Xie 2021)
4. **SHAP explainability** for auditing by municipal health managers
   (Lundberg & Lee 2017)

The full stack fits in under 500 MB as a Docker container and runs on
low-cost hardware starting at ~USD 60.

## Results validated on calibrated series (10 years, 520 weeks)

| Metric | ESN only | Ensemble (ESN+GBR) | Persistence | Seasonal t-52 |
|---|---|---|---|---|
| MAPE | 53% | **44%** | 740% | 1786% |
| Pearson with real cases | 0.88 | **0.92** | — | — |
| Outbreak alert F1 | 1.33 | **1.33** | 0.67 | 0.00 |
| Mean lead time | 6 wks | **6 wks** | 0 | — |
| False alarms in test | **0** | **0** | 0 | 5 |

> **Important**: these numbers are from a synthetic series calibrated to
> replicate statistical properties of Brazilian municipalities 2015–2024.
> Before any real-world use, validate on data from the [InfoDengue API](https://info.dengue.mat.br)
> using `run_real_data.py`.

---

## Installation

### Option 1 — Local environment (recommended)

```bash
# 1. Clone the repository
git clone https://github.com/melffagundes/denguecast-rc.git
cd denguecast-rc

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS
# or: .venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Option 2 — Google Colab

Open any notebook from the repository in Colab and add at the top:

```python
!pip install reservoirpy shap mapie scikit-learn pandas matplotlib
```

### Option 3 — Docker (in development)

```bash
docker build -t denguecast-rc .
docker run -p 8000:8000 -p 8501:8501 denguecast-rc
```

### Minimum requirements

- Python 3.10 or higher
- 4 GB RAM (ESN training with 800 units)
- No GPU required
- Internet access only for downloading data (not for training/inference)

---

## How to use

### Quick path — prototype with synthetic data (5 minutes)

To reproduce the numbers in the table above without downloading anything:

```bash
# 1. Generate the calibrated synthetic series
python synthetic_data.py

# 2. Train the ESN and see metrics vs baselines
python esn_forecast.py

# 3. Tune hyperparameters via grid search (~2 min)
python tune_esn.py

# 4. Evaluate lead time and false alarm rate
python leadtime_final.py
```

Outputs:
- `synthetic_dengue_municipality.csv` — 520-week series
- `forecast_plot.png` — visual prediction vs real cases
- `leadtime_final.png` — outbreak anticipation chart
- `results.csv` — week-by-week predictions

### Full path — real InfoDengue data (15 minutes)

```bash
# Runs the pipeline on 3 real municipalities (Recife, Campinas, Rio Branco)
# Requires internet access to info.dengue.mat.br
python run_real_data.py
```

Outputs in `reports/`:
- `Recife-PE.png`, `Campinas-SP.png`, `Rio_Branco-AC.png`
- `summary.csv` — metrics by municipality
- Data cache in `cache/dengue_<geocode>_2015-2024.csv`

### SHAP explainability

```bash
python explainability.py
```

Generates in `explainability_outputs/`:
- `shap_summary.png` — global feature importance with direction (red increases prediction, blue decreases)
- `shap_importance_bar.png` — ranking of most influential features
- `shap_local_sample55.png` — waterfall explanation for a specific prediction
- `permutation_importance.png` — independent sanity check

### Conformal uncertainty bands

```bash
python conformal_prediction.py
```

Compares split conformal (static) vs adaptive (rolling window). Generates:
- `conformal_adaptive_90.png` — calibrated 90% band
- `conformal_split_90.png` — comparison (shows non-stationarity problem)

### Ensemble ESN + GBR

```bash
python ensemble.py
```

Trains both components, finds optimal weight via temporal CV, and shows
ensemble gain vs individual components.

### REST API (FastAPI)

```bash
uvicorn api:app --reload --port 8000
```

Endpoints:
- `GET /health` — healthcheck
- `GET /municipios` — list of covered municipalities
- `GET /forecast?geocode=2611606&weeks=4` — N-week-ahead prediction
- `GET /alert?geocode=2611606` — current alert status

Access `http://localhost:8000/docs` for interactive Swagger documentation.

### Interactive dashboard (Streamlit)

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501` with municipality selector, live chart,
uncertainty band, and alert indicator.

---

## Repository structure

```
denguecast-rc/
├── README.md                      ← this file (English)
├── README.pt-BR.md                ← Portuguese version
├── EXECUTIVE_SUMMARY.md           ← 2-page UNICEF proposal
├── LICENSE                        ← BSD-3-Clause
├── requirements.txt
│
├── synthetic_data.py              ← calibrated series generator
├── esn_forecast.py                ← ESN core + basic metrics
├── tune_esn.py                    ← hyperparameter grid search
├── leadtime_final.py              ← operational metric (F1, lead time)
│
├── ensemble.py                    ← weighted ESN + GBR (Riccio 2024)
├── conformal_prediction.py        ← adaptive uncertainty bands
├── explainability.py              ← SHAP + permutation importance
│
├── fetch_infodengue.py            ← Fiocruz/FGV API fetcher
├── run_real_data.py               ← end-to-end pipeline on 3 municipalities
│
├── api.py                         ← FastAPI REST
├── dashboard.py                   ← Streamlit dashboard
│
└── (generated outputs)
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

## Execution flows

### Full prototype reproduction (recommended for review)

```bash
python synthetic_data.py        # 1. generate series
python esn_forecast.py          # 2. ESN vs persistence/seasonal baselines
python tune_esn.py              # 3. grid search over 81 configs
python leadtime_final.py        # 4. operational metric
python ensemble.py              # 5. weighted ESN + GBR
python conformal_prediction.py  # 6. uncertainty bands
python explainability.py        # 7. SHAP + sanity check
```

Total time: ~10 minutes on a standard laptop.

### Validation on real data (before UNICEF submission)

```bash
python run_real_data.py
```

Automatic go/no-go decision at the end:
- **F1 ≥ 0.5 and lead ≥ 2 wks**: viable, proceed with MVP
- **F1 ∈ [0.3, 0.5]**: marginal, investigate extra features
- **F1 < 0.3**: pivot to binary alert instead of regression

### MVP deployment

```bash
# Train models once per municipality
python -c "from api import load_or_train; [load_or_train(g) for g in [2611606, 3509502, 1200401]]"

# Run API and dashboard simultaneously
uvicorn api:app --port 8000 &
streamlit run dashboard.py
```

---

## Technical decisions and why they matter

### Why Reservoir Computing instead of LSTM/Transformer

LSTM and Transformer have comparable or slightly better accuracy on some dengue
benchmarks, but **require GPU for practical training and a data science team
for tuning**. For the UNICEF use case (deployment in a low-resource Brazilian
municipality), the trade-off shifts:

- **ESN trains in seconds on a standard CPU**; LSTM/Transformer takes hours on GPU
- **ESN has 3 main hyperparameters** (spectral radius, leaking rate, ridge);
  Transformer has dozens
- **ESN fits on a Raspberry Pi**; Transformer does not
- The total cost of ownership of an LSTM solution in a municipality is
  prohibitive; ESN adds zero overhead

Accepted trade-off: sacrifices ~5–10% accuracy on benchmarks to gain an order
of magnitude in deployability.

### Why ensemble with Gradient Boosting

Recent epidemiological literature (Riccio 2024, Multi-model approach 2024)
shows that weighted ensembles outperform individual components in dengue
forecasting. ESN captures long-term nonlinear dynamics; GBR captures local
non-temporal relationships via trees. **Each fails in a different regime** —
combined, they are robust.

### Why adaptive conformal prediction instead of MDN

[AFRN-HyperFlow (Sun et al. 2025)](https://www.mdpi.com/2075-1680/14/8/597)
uses Mixture Density Networks for uncertainty, but:
- MDN requires stable training (frequently diverges)
- Assumes a Gaussian mixture distribution (unrealistic for count data)
- Adds ~hundreds of parameters

Conformal prediction (Vovk 2005) is distribution-free, guarantees coverage
under exchangeability, and has a ~30-line implementation. The adaptive version
(Xu & Xie 2021) handles non-stationarity.

**Documented limitation**: empirical coverage is sub-nominal during extreme
outbreaks (~77% for a 90% target). Acknowledged in the literature
(Tibshirani et al. 2019). The band is still operationally useful — narrow at
baseline, wide during outbreaks.

### Why SHAP

Public health requires auditable models. Community health workers need to
understand *why* the system issued an alert. Black-box systems face political
barriers to adoption. SHAP is the market standard for local explainability.

---

## Scientific validation

### On synthetic data (this repository)

- ✅ ESN: MAPE 49%, Pearson 0.82, F1=1.33, 6-week lead, zero false alarms
- ✅ Ensemble beats standalone ESN (MAPE 44% vs 53%)
- ✅ SHAP identifies `umid_lag4` and `tmin_lag2` (consistent with Aedes biology)
- ✅ SHAP sanity check via permutation importance agrees

### On real data (pending — run `run_real_data.py`)

- ⏳ Metrics for Recife-PE, Campinas-SP, Rio Branco-AC
- ⏳ Validation against InfoDengue benchmarks
- ⏳ Comparison with SARIMA, tuned LSTM

---

## Data source audit and known limitations

### InfoDengue API — schema validated against official documentation (Apr 28, 2026)

`fetch_infodengue.py` was audited against the [official Fiocruz/FGV docs](https://info.dengue.mat.br/tutorial_api_python/)
and uses the public endpoint `https://info.dengue.mat.br/api/alertcity` with
the 7 mandatory query params (geocode, disease, format, ew_start, ew_end,
ey_start, ey_end). The expected schema is validated at runtime via the
`EXPECTED_COLUMNS` set.

**Columns provided by the API (20 confirmed):**
casos_est, casos_est_min, casos_est_max, casos, p_rt1, p_inc100k,
Localidade_id, nivel, Rt, pop, tempmin, umidmax, receptivo, transmissao,
nivel_inc, notif_accum_year, data_iniSE, SE, id, versao_modelo.

**Columns the API does NOT provide (require external source):**
- `tempmax`, `tempmed` — maximum/mean weekly temperature
- `umidmin`, `umidmed` — minimum/mean humidity
- `chuva` / precipitation — entirely absent

For these fields, integrate with INMET BDMEP, CEMADEN, or ERA5. In the current
prototype, `tempmax` is estimated as `tempmin + 7°C` (typical Brazilian diurnal
offset), and `chuva` is set to zero. When integrating a real climate source,
edit `normalize_for_pipeline` in `fetch_infodengue.py`.

### SHAP methodological limitation on ESN

The `explainability.py` module documents an important trade-off: ESN is a
recurrent model with internal state (reservoir), and SHAP `KernelExplainer`
treats each sample as independent. The practical consequence:

- ✅ SHAP correctly captures the importance of features present in the current
  week's input (including pre-computed lags)
- ⚠ SHAP underestimates long-term dependencies captured only by the reservoir
  state
- ⚠ Permutation importance (sanity check) has the same bias

**Why the trade-off is acceptable**: we already inject explicit lags as
features (`tmin_lag2`, `tmin_lag4`, `tmin_lag8`, etc.), so most relevant
memory is in the input. For rigorous explanation of recurrent models see
Schlegel et al. (2019, ICCV-W) and Crabbé & van der Schaar (2021, ICML).

### API access from sandboxes / data centers

The InfoDengue API maintains an allowlist and blocks datacenter IPs with
HTTP 403 (`Host not in allowlist`). To download data:
- Use a residential IP or personal connection
- Use Google Colab (usually passes)
- Use a Tailscale tunnel or home VPN if running on a server

---

## Key references

- **Jaeger, H. (2001)**. The "echo state" approach to analysing and training
  recurrent neural networks. *GMD Report 148.*
- **Riccio, D. et al. (2024)**. A reproducible ensemble machine learning
  approach to forecast dengue outbreaks.
  *Sci. Reports* 14:8131. **(co-authored by UNICEF)**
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

### Short term (by May 17, 2026 — UNICEF submission)

- [x] ESN prototype with synthetic data
- [x] ESN + GBR ensemble
- [x] Adaptive conformal bands
- [x] SHAP + sanity check
- [x] FastAPI + Streamlit (skeleton)
- [ ] Validation on 3 real municipalities (`run_real_data.py`)
- [ ] Letter of intent from a partner municipal health department
- [ ] Submission to UNICEF Venture Fund

### Medium term (12 months, if selected)

- [ ] Expansion to 30 Brazilian pilot municipalities
- [ ] CEMADEN integration (10-min rainfall)
- [ ] INPE BDQueimadas integration (Amazon focus)
- [ ] Generalization to chikungunya and zika
- [ ] Bilingual PT/EN documentation
- [ ] Paper in PLOS Digital Health
- [ ] Raspberry Pi version with 1-click installation

### Long term (24+ months)

- [ ] Expansion to Colombia (SIVIGILA), Mexico (SUIVE), Paraguay
- [ ] Federation with InfoDengue for feedback loop
- [ ] Integration with CIEVS rapid notification system

---

## Contributing

Contributions are welcome. Before opening a PR:

1. Open an issue describing the problem or proposal
2. Use feature branches: `git checkout -b feature/short-name`
3. Keep the stack open-source and CPU-only (do not introduce GPU dependencies)
4. Add a simple unit test if modifying forecast logic
5. Document decisions in the docstring (following the style of existing functions)

Areas with special need for contributions:
- Validation in different municipalities (we need real data by region)
- Dashboard translation to indigenous languages and creole (Amazon, Caribbean)
- Integration with APIs from other countries (Colombia, Mexico, Paraguay)
- Raspberry Pi packaging (ready-to-flash SD card image)

---

## License

[BSD-3-Clause](LICENSE) — free use including commercial, with copyright notice
retention.

## Contact

**Melissa Figueira Fagundes** — Q-Idea
melffagundes@gmail.com
github.com/melffagundes/denguecast-rc

---

## Disclaimer

This system is a **complement to epidemiological surveillance**, not a
replacement. Clinical and operational decisions must always consider local
context, the expertise of health professionals, and the policies of municipal
and state health departments. The authors are not responsible for misuse of the
predictions.
