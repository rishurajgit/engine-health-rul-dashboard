# Turbofan Engine Health: Remaining Useful Life (RUL) Prediction & Dashboard

Predict how many flight cycles a jet engine has left before failure, and present engine health
in an interactive dashboard. Built on NASA's **C-MAPSS** turbofan degradation simulation (FD001).

**Result in one line:** XGBoost predicts engine Remaining Useful Life to within **10.9 cycles RMSE** (vs 41.9 for a mean baseline), and flags **every engine that was within 30 cycles of failure** as Critical or Warning.

![Fleet overview](docs/screenshots/01_fleet_overview.png)
![Engine drill-down](docs/screenshots/03_engine_drilldown.png)


## Key insights
- **Early warning works where it matters.** Of 25 test engines truly within 30 cycles of failure, 22 were flagged Critical and the other 3 Warning; none was classed Healthy. Of 23 engines flagged Critical, 22 truly were (96% precision).
- **Errors are balanced, not biased.** 53 of 100 predictions were early (safe side), 47 late; 72 of 100 were within 10 cycles.
- **Degradation shows up in a few sensors.** Smoothed `s4`, `s11`, `s15` plus drift-from-baseline features carry most of the signal; one-cycle raw readings carry almost none.
- **Early-life RUL is inherently fuzzy.** Healthy engines have RMSE 13.7 cycles vs 3.0 near failure, because wear is barely visible early on. This is a data limit, not just a model limit.
- **Business reading:** maintenance planners could schedule inspections from the priority list, ranked by predicted RUL, with low risk of missing an engine that is close to failure on this dataset.

## Dashboard
```bash
streamlit run dashboard/app.py
```
- **Fleet overview:** risk KPIs, fleet risk mix, 15 engines closest to failure, filterable maintenance priority list
- **Engine drill-down:** predicted RUL over an engine's life with Critical/Warning zones, plus standardised sensor trends
- **Model performance:** model comparison, predicted vs actual RUL, top features

![Priority list](docs/screenshots/02_priority_list.png)
![Model performance](docs/screenshots/04_model_performance.png)

A Power BI / Tableau version can be built from `python -m src.export_bi` (see `dashboard/POWERBI_GUIDE.md`).

## Dataset
- 100 training engines (run to failure) and 100 test engines (cut off before failure)
- 21 sensors + 3 operating settings per cycle; 20,631 training rows
- Source: NASA Prognostics Data Repository (C-MAPSS). FD001 = one operating condition, one fault mode.

## Key EDA findings
| Finding | Detail |
|---|---|
| Engine life varies a lot | 128 to 362 cycles, median 199 |
| 7 columns carry no signal | `s1, s5, s10, s16, s18, s19, op_setting_3` are constant; `s6` is near-constant |
| Clear degradation signal | `s11, s4, s12, s7, s15, s21` drift steadily toward failure (|r| with RUL: 0.71 to 0.78) |
| Raw sensors are noisy | Smoothing and slope features should help |

Figures are in `reports/figures/`.

## Results (100 held-out test engines, RUL at last observed cycle)
| Model | CV RMSE | Test RMSE | Test MAE | NASA score |
|---|---|---|---|---|
| Baseline (mean RUL) | 41.67 | 41.94 | 34.83 | 33,354 |
| Ridge Regression | 16.17 | 16.03 | 12.96 | 411 |
| Random Forest | 11.97 | 12.30 | 9.04 | 218 |
| **XGBoost** | **10.24** | **10.91** | **7.85** | **176** |

CV = 5-fold, grouped by engine. RMSE/MAE in cycles; NASA score: lower is better, penalises late predictions more.

**Accuracy depends on proximity to failure**, which is the case that matters operationally:

| True RUL | Engines | RMSE (cycles) |
|---|---|---|
| 0-30 (near failure) | 25 | 3.0 |
| 31-70 | 17 | 6.6 |
| 71-125 (healthy) | 58 | 13.7 |

**What drives predictions:** smoothed sensor levels (55% of total importance) and drift from each engine's
own healthy baseline (39%), led by `s4` (LPT outlet temperature), `s11` (HPC static pressure) and `s15` (bypass ratio).
Raw single-cycle readings contribute under 4%, which confirms that the feature engineering mattered.

**Limitations (honest notes)**
- FD001 only: one operating condition and one fault mode. Results will not transfer directly to FD002-FD004.
- RUL targets are capped at 125, so "healthy" engines are only distinguishable as "at least ~125 cycles left".
- Hyperparameters are hand-chosen, not exhaustively tuned. Gains from tuning would likely be modest.
- Risk bands (Critical <= 30, Warning <= 70 predicted cycles) are an assumption, not an industry standard.

## Design decisions
- **RUL cap at 125 cycles.** Degradation is not observable early in life, so a piece-wise linear target
  is the standard convention and gives models a learnable target.
- **Trailing-only features.** Rolling mean / std / slope and drift-from-baseline use only past cycles.
  `tests/test_features.py` verifies that removing future rows does not change earlier features.
- **Engine-level splits** (GroupKFold by unit) so cycles from one engine never appear in both train and validation.

## Project structure
```
data/raw/        original C-MAPSS files (FD001)
src/data.py      loading + RUL labels
src/eda.py       exploratory analysis, writes figures
src/features.py  feature engineering (71 features)
src/metrics.py   RMSE, MAE, NASA asymmetric score
src/train.py     model comparison with engine-grouped CV
docs/screenshots/ dashboard screenshots
src/export_bi.py  tidy CSVs for Power BI / Tableau
dashboard/app.py  Streamlit dashboard
src/evaluate.py  diagnostics, feature importance, dashboard exports
reports/         model_comparison.csv, engine_health_summary.csv, predictions
tests/           leakage and label tests
```

## Reproduce
```bash
pip install -r requirements.txt
python -m src.eda
python -m src.features
python -m src.train baseline ridge xgboost random_forest && python -m src.train aggregate
python -m src.evaluate
pytest
```

## Possible next steps
- Extend to FD002-FD004 (multiple operating conditions and fault modes)
- Smooth per-cycle predictions (e.g. rolling median) and add prediction intervals
- Sequence models (LSTM / 1D-CNN) as a comparison to the gradient-boosted trees
- Tune the Critical/Warning thresholds against real maintenance costs

## Data credit
A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data Repository.
