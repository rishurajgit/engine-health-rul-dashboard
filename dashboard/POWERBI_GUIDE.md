# Recreating the dashboard in Power BI / Tableau Public

Run `python -m src.export_bi`, then load the CSVs in `reports/bi_export/`.

**Model:** `dim_engine_health[unit]` (1) -> (many) `fact_engine_cycles[unit]`.

| Page | Visuals |
|---|---|
| Fleet overview | 4 KPI cards (count of engines by `risk`), donut of `risk`, bar of 15 lowest `pred_RUL`, table sorted by `pred_RUL` |
| Engine drill-down | Slicer on `unit`; line chart `cycle` vs `pred_RUL`; line chart of sensors `s4, s11, s15` |
| Model performance | Clustered bar of `test_RMSE` by model; scatter `true_RUL` vs `pred_RUL` |

Tips: sort `risk` by `risk_order`; colour Critical red / Warning orange / Healthy green; add a constant line at 30 and 70 on the RUL chart.
