"""Export tidy tables for Power BI / Tableau (star-schema style: 1 engine table + 1 cycle fact table)."""
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports"
OUT = R / "bi_export"; OUT.mkdir(exist_ok=True)

eng = pd.read_csv(R / "engine_health_summary.csv")
eng["abs_error"] = eng["error"].abs()
eng["risk_order"] = eng["risk"].map({"Critical": 1, "Warning": 2, "Healthy": 3})
eng.to_csv(OUT / "dim_engine_health.csv", index=False)

cyc = pd.read_csv(R / "test_predictions_all_cycles.csv")
cyc["risk_order"] = cyc["risk"].map({"Critical": 1, "Warning": 2, "Healthy": 3})
cyc.to_csv(OUT / "fact_engine_cycles.csv", index=False)

pd.read_csv(R / "model_comparison.csv").to_csv(OUT / "model_comparison.csv", index=False)
pd.read_csv(R / "feature_importance.csv", index_col=0).head(20).rename_axis("feature").to_csv(OUT / "feature_importance_top20.csv")
print({p.name: len(pd.read_csv(p)) for p in OUT.glob("*.csv")})
