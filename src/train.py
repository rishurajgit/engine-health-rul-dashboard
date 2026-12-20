"""Day 2: train and compare RUL models.

1. Engine-grouped 5-fold CV on the training set (no engine appears in both train and validation).
2. Refit the best config on all training engines and score on the official test set
   (RUL at the last observed cycle of each of the 100 test engines).
"""
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.features import feature_columns
from src.metrics import summarise

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42


def candidates() -> dict:
    return {
        "Baseline (mean RUL)": DummyRegressor(strategy="mean"),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=10, max_features=0.3, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(
            n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8,
            colsample_bytree=0.6, min_child_weight=5, reg_lambda=2.0, n_jobs=-1, random_state=SEED),
    }


def cross_validate(model, X, y, groups, n_splits=5) -> dict:
    """Engine-grouped CV; metrics are computed over all cycles of the held-out engines."""
    from sklearn.base import clone
    preds = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        preds[va] = m.predict(X.iloc[va])
    return summarise(y, np.clip(preds, 0, None))


SLUGS = {"Baseline (mean RUL)": "baseline", "Ridge Regression": "ridge",
         "Random Forest": "random_forest", "XGBoost": "xgboost"}


def train_one(name: str):
    """Train/evaluate a single model and cache its result so runs are resumable."""
    train = pd.read_parquet(PROC / "train_features.parquet")
    test_last = pd.read_parquet(PROC / "test_features_last_cycle.parquet")
    cols = feature_columns(train)
    X, y, groups = train[cols], train["RUL"], train["unit"]
    X_test, y_test = test_last[cols], test_last["RUL"]

    model = candidates()[name]
    t0 = time.time()
    cv = cross_validate(model, X, y, groups)
    model.fit(X, y)
    test = summarise(y_test, np.clip(model.predict(X_test), 0, None))
    row = {"model": name,
           **{f"cv_{k}": round(v, 2) for k, v in cv.items()},
           **{f"test_{k}": round(v, 2) for k, v in test.items()}}
    MODELS.mkdir(exist_ok=True); (REPORTS / "_partial").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": cols, "name": name}, MODELS / f"{SLUGS[name]}.joblib")
    json.dump(row, open(REPORTS / "_partial" / f"{SLUGS[name]}.json", "w"))
    print(f"{name:22s} CV RMSE={cv['RMSE']:.2f} | TEST RMSE={test['RMSE']:.2f} "
          f"MAE={test['MAE']:.2f} NASA={test['NASA_score']:.0f}  ({time.time()-t0:.0f}s)")


def aggregate():
    rows = [json.load(open(REPORTS / "_partial" / f"{slug}.json")) for slug in SLUGS.values()]
    results = pd.DataFrame(rows).drop(columns=["cv_NASA_score"])  # summed over all cycles: not comparable to test
    results.to_csv(REPORTS / "model_comparison.csv", index=False)
    best = results.sort_values("cv_RMSE").iloc[0]["model"]
    shutil.copy(MODELS / f"{SLUGS[best]}.joblib", MODELS / "best_model.joblib")
    json.dump({"best_model": best, "n_features": 71, "rul_cap": 125}, open(MODELS / "model_card.json", "w"), indent=2)
    print(results.to_string(index=False)); print("\nBest by CV RMSE:", best)


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args == ["aggregate"]:
        aggregate()
    else:
        for a in (args or list(SLUGS.values())):
            train_one({v: k for k, v in SLUGS.items()}[a])
