# Turbofan Engine Health: Remaining Useful Life (RUL) Prediction & Dashboard

Predict how many flight cycles a jet engine has left before failure, and present engine health
in an interactive dashboard. Built on NASA's **C-MAPSS** turbofan degradation simulation (FD001).

> **Status:** Day 1 of (data, EDA, feature engineering). Modelling and dashboard follow.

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

## Design decisions
- **RUL cap at 125 cycles.** Degradation is not observable early in life, so a piece-wise linear target
  is the standard convention and gives models a learnable target.
- **Trailing-only features.** Rolling mean / std / slope and drift-from-baseline use only past cycles.
  `tests/test_features.py` verifies that removing future rows does not change earlier features.
- **Engine-level splits** (coming in modelling) so cycles from one engine never appear in both train and validation.

## Project structure
```
data/raw/        original C-MAPSS files (FD001)
src/data.py      loading + RUL labels
src/eda.py       exploratory analysis, writes figures
src/features.py  feature engineering (71 features)
tests/           leakage and label tests
```

## Reproduce
```bash
pip install -r requirements.txt
python -m src.eda
python -m src.features
pytest
```
