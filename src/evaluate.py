"""Day 2 evaluation: diagnostics, feature importance, and prediction exports for the dashboard."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.metrics import rmse, mae

ROOT = Path(__file__).resolve().parents[1]
PROC, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
FIG = REPORTS / "figures"; FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

# Maintenance-style risk bands on predicted RUL (cycles). Thresholds are a project assumption.
def risk_band(rul):
    return np.select([rul <= 30, rul <= 70], ["Critical", "Warning"], default="Healthy")


def main():
    bundle = joblib.load(MODELS / "xgboost.joblib")
    model, cols = bundle["model"], bundle["features"]
    last = pd.read_parquet(PROC / "test_features_last_cycle.parquet")
    allc = pd.read_parquet(PROC / "test_features_all_cycles.parquet")

    # ---- last-cycle predictions (official evaluation) ----
    last["pred_RUL"] = np.clip(model.predict(last[cols]), 0, None)
    last["error"] = last["pred_RUL"] - last["RUL"]
    print(f"Test RMSE={rmse(last.RUL, last.pred_RUL):.2f}  MAE={mae(last.RUL, last.pred_RUL):.2f}")
    print(f"Late (over-estimated) predictions: {(last.error > 0).sum()} / 100 | early: {(last.error < 0).sum()} / 100")

    # accuracy depends on how close to failure the engine is: what matters most operationally
    bins = pd.cut(last["RUL"], [-1, 30, 70, 125], labels=["0-30 (near failure)", "31-70", "71-125 (healthy)"])
    by_bucket = last.groupby(bins, observed=True).apply(
        lambda d: pd.Series({"engines": len(d), "RMSE": rmse(d.RUL, d.pred_RUL), "MAE": mae(d.RUL, d.pred_RUL),
                             "mean_error": d.error.mean()}), include_groups=False).round(2)
    print("\nError by true-RUL bucket:\n", by_bucket.to_string())
    by_bucket.to_csv(REPORTS / "error_by_rul_bucket.csv")

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(last.RUL, last.pred_RUL, s=28, alpha=0.75, color="#2b6cb0")
    ax.plot([0, 125], [0, 125], "r--", lw=1, label="perfect")
    ax.set(xlabel="True RUL (cycles)", ylabel="Predicted RUL (cycles)", title="XGBoost: predicted vs true RUL (100 test engines)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "04_pred_vs_true.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(last.error, bins=20, ax=ax, color="#2b6cb0"); ax.axvline(0, color="crimson", ls="--")
    ax.set(title="Prediction error at last cycle (negative = early, safe side)", xlabel="predicted - true (cycles)")
    fig.tight_layout(); fig.savefig(FIG / "05_error_distribution.png", dpi=150); plt.close(fig)

    imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    imp.to_csv(REPORTS / "feature_importance.csv", header=["importance"])
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5)); top.plot.barh(ax=ax, color="#2b6cb0")
    ax.set(title="XGBoost top-15 features", xlabel="importance (gain-based)")
    fig.tight_layout(); fig.savefig(FIG / "06_feature_importance.png", dpi=150); plt.close(fig)
    print("\nTop 10 features:\n", imp.head(10).round(3).to_string())
    kinds = {k: imp[[c for c in cols if c.endswith(k)]].sum() for k in ["_mean10", "_std10", "_slope10", "_delta"]}
    kinds["raw sensors + cycle"] = imp[[c for c in cols if "_" not in c or c == "cycle"]].sum()
    print("\nImportance by feature family:", {k: round(float(v), 3) for k, v in kinds.items()})

    res = pd.read_csv(REPORTS / "model_comparison.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    sns.barplot(data=res, y="model", x="test_RMSE", ax=ax, color="#2b6cb0")
    for i, v in enumerate(res.test_RMSE): ax.text(v + 0.5, i, f"{v:.1f}", va="center")
    ax.set(title="Test RMSE by model (lower is better)", xlabel="RMSE (cycles)", ylabel="")
    fig.tight_layout(); fig.savefig(FIG / "07_model_comparison.png", dpi=150); plt.close(fig)

    # ---- exports for the dashboard (Day 3) ----
    allc["pred_RUL"] = np.clip(model.predict(allc[cols]), 0, None)
    allc["risk"] = risk_band(allc["pred_RUL"])
    key = ["unit", "cycle", "pred_RUL", "risk"] + [c for c in cols if c in ("s2", "s3", "s4", "s7", "s11", "s12", "s15", "s21")]
    allc[key].round(3).to_csv(REPORTS / "test_predictions_all_cycles.csv", index=False)

    summary = last[["unit", "cycle", "RUL", "pred_RUL", "error"]].rename(columns={"cycle": "last_cycle", "RUL": "true_RUL"})
    summary["risk"] = risk_band(summary["pred_RUL"])
    summary.round(2).sort_values("pred_RUL").to_csv(REPORTS / "engine_health_summary.csv", index=False)
    print("\nRisk band counts (last cycle):", summary.risk.value_counts().to_dict())


if __name__ == "__main__":
    main()
