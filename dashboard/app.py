"""Engine Health Dashboard: fleet overview + per-engine drill-down.  Run: streamlit run dashboard/app.py"""
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPORTS = Path(__file__).resolve().parents[1] / "reports"
COLORS = {"Critical": "#c53030", "Warning": "#dd8a1b", "Healthy": "#2f855a"}
CRIT, WARN = 30, 70  # predicted-RUL thresholds (cycles), must match src/evaluate.py

st.set_page_config(page_title="Turbofan Engine Health", page_icon="✈️", layout="wide")


@st.cache_data
def load():
    summary = pd.read_csv(REPORTS / "engine_health_summary.csv")
    cycles = pd.read_csv(REPORTS / "test_predictions_all_cycles.csv")
    models = pd.read_csv(REPORTS / "model_comparison.csv")
    return summary, cycles, models


summary, cycles, models = load()
st.title("✈️ Turbofan Engine Health Monitor")
st.caption("Remaining Useful Life (RUL) predicted by XGBoost on NASA C-MAPSS FD001, 100 held-out test engines.")
page = st.sidebar.radio("View", ["Fleet overview", "Engine drill-down", "Model performance"])

if page == "Fleet overview":
    counts = summary["risk"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engines monitored", len(summary))
    c2.metric("🔴 Critical (≤30 cycles)", int(counts.get("Critical", 0)))
    c3.metric("🟠 Warning (31–70)", int(counts.get("Warning", 0)))
    c4.metric("🟢 Healthy (>70)", int(counts.get("Healthy", 0)))

    left, right = st.columns([1, 2])
    fig = px.pie(summary, names="risk", color="risk", color_discrete_map=COLORS, hole=0.55, title="Fleet risk mix")
    left.plotly_chart(fig, width="stretch")
    ranked = summary.sort_values("pred_RUL").head(15)
    fig = px.bar(ranked, x="pred_RUL", y=ranked["unit"].astype(str), color="risk", color_discrete_map=COLORS,
                 orientation="h", title="15 engines closest to failure", labels={"pred_RUL": "Predicted RUL (cycles)", "y": "Engine"})
    fig.update_yaxes(type="category", autorange="reversed", title="Engine")  # IDs are labels, not numbers
    right.plotly_chart(fig, width="stretch")

    st.subheader("Maintenance priority list")
    risk_filter = st.multiselect("Risk level", list(COLORS), default=["Critical", "Warning"])
    view = summary[summary["risk"].isin(risk_filter)].sort_values("pred_RUL")
    st.dataframe(view.rename(columns={"unit": "Engine", "last_cycle": "Cycles flown", "pred_RUL": "Predicted RUL",
                                      "true_RUL": "Actual RUL", "error": "Error", "risk": "Risk"}), hide_index=True, width="stretch")

elif page == "Engine drill-down":
    unit = st.sidebar.selectbox("Engine", summary.sort_values("pred_RUL")["unit"], format_func=lambda u: f"Engine {u}")
    row = summary[summary["unit"] == unit].iloc[0]
    d = cycles[cycles["unit"] == unit]
    c1, c2, c3 = st.columns(3)
    c1.metric("Cycles flown", int(row["last_cycle"]))
    c2.metric("Predicted RUL", f"{row['pred_RUL']:.0f} cycles")
    c3.metric("Risk", row["risk"])

    fig = go.Figure(go.Scatter(x=d["cycle"], y=d["pred_RUL"], mode="lines", line=dict(color="#2b6cb0", width=2.5), name="Predicted RUL"))
    fig.add_hrect(y0=0, y1=CRIT, fillcolor=COLORS["Critical"], opacity=0.12, line_width=0)
    fig.add_hrect(y0=CRIT, y1=WARN, fillcolor=COLORS["Warning"], opacity=0.12, line_width=0)
    fig.update_layout(title=f"Engine {unit}: predicted RUL over its life", xaxis_title="Cycle", yaxis_title="Predicted RUL (cycles)")
    st.plotly_chart(fig, width="stretch")

    sensors = [c for c in d.columns if c.startswith("s")]
    chosen = st.multiselect("Sensors", sensors, default=["s4", "s11", "s15"])
    if chosen:
        z = d.set_index("cycle")[chosen]
        z = (z - z.mean()) / z.std()  # standardise so differently-scaled sensors share one axis
        st.plotly_chart(px.line(z, title="Sensor trends (standardised)", labels={"value": "z-score"}), width="stretch")

else:
    st.subheader("Model comparison")
    st.dataframe(models, hide_index=True, width="stretch")
    st.plotly_chart(px.bar(models, x="test_RMSE", y="model", orientation="h", title="Test RMSE (lower is better)"), width="stretch")
    fig = px.scatter(summary, x="true_RUL", y="pred_RUL", color="risk", color_discrete_map=COLORS, title="Predicted vs actual RUL")
    fig.add_shape(type="line", x0=0, y0=0, x1=125, y1=125, line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig, width="stretch")
    imp = pd.read_csv(REPORTS / "feature_importance.csv", index_col=0).head(12)
    st.plotly_chart(px.bar(imp[::-1], x="importance", orientation="h", title="Top features"), width="stretch")
