"""Feature engineering for RUL prediction.

All rolling features are *trailing* (use the current and earlier cycles of the same engine only),
so a row never sees the future. This matters because at deployment time we only know the past.
"""
import numpy as np
import pandas as pd

from src.data import SENSOR_COLS, SETTING_COLS, load_train, load_test

# Zero-variance in FD001 (single operating condition, no fault-mode variation) -> no signal.
# s6 is almost constant (std ~0.001) and adds only noise, so it is dropped too.
DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
KEEP_SENSORS = [s for s in SENSOR_COLS if s not in DROP_SENSORS]  # 14 informative sensors

WINDOW = 10      # smoothing window in cycles
SLOPE_WINDOW = 10
BASELINE_CYCLES = 20  # healthy-baseline period


def _rolling_slope(x: np.ndarray) -> float:
    """Least-squares slope of a short window; captures how fast a sensor is drifting."""
    n = len(x)
    if n < 2:
        return 0.0
    t = np.arange(n)
    t = t - t.mean()
    return float((t * (x - x.mean())).sum() / (t ** 2).sum())


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")

    new_cols = {}
    for s in KEEP_SENSORS:
        roll = g[s].rolling(WINDOW, min_periods=1)
        new_cols[f"{s}_mean{WINDOW}"] = roll.mean().reset_index(level=0, drop=True)
        new_cols[f"{s}_std{WINDOW}"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
        new_cols[f"{s}_slope{SLOPE_WINDOW}"] = (
            g[s].rolling(SLOPE_WINDOW, min_periods=2)
            .apply(_rolling_slope, raw=True)
            .reset_index(level=0, drop=True)
            .fillna(0.0)
        )
        # deviation from the engine's own healthy baseline (first 20 cycles):
        # engines start at slightly different "healthy" levels, so relative drift is more telling.
        # For cycles <= 20 the baseline is the expanding mean so far (no peeking ahead);
        # after that it is frozen at the mean of the first 20 cycles.
        expanding = g[s].expanding().mean().reset_index(level=0, drop=True)
        frozen = g[s].transform(lambda x: x.iloc[:BASELINE_CYCLES].mean())
        baseline = expanding.where(df["cycle"] <= BASELINE_CYCLES, frozen)
        new_cols[f"{s}_delta"] = df[s] - baseline

    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    base = ["cycle"] + KEEP_SENSORS
    engineered = [c for c in df.columns if c.endswith((f"_mean{WINDOW}", f"_std{WINDOW}", f"_slope{SLOPE_WINDOW}", "_delta"))]
    return base + engineered


def last_cycle_per_unit(df: pd.DataFrame) -> pd.DataFrame:
    """Test-time: we predict RUL at the final observed cycle of each engine."""
    return df.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit")


def build_and_save(out_dir):
    from pathlib import Path
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    train = add_features(load_train())
    test_df, test_rul = load_test()
    test_all = add_features(test_df)
    test_last = last_cycle_per_unit(test_all).join(test_rul)

    train.to_parquet(out_dir / "train_features.parquet", index=False)
    test_all.to_parquet(out_dir / "test_features_all_cycles.parquet", index=False)
    test_last.reset_index().to_parquet(out_dir / "test_features_last_cycle.parquet", index=False)
    return train, test_all, test_last


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    train, test_all, test_last = build_and_save(root / "data" / "processed")
    cols = feature_columns(train)
    print(f"train: {train.shape}  test(all cycles): {test_all.shape}  test(last cycle/unit): {test_last.shape}")
    print(f"feature count: {len(cols)}  (14 sensors x 4 engineered + 14 raw + cycle)")
    print("NaNs in features -> train:", int(train[cols].isna().sum().sum()), " test:", int(test_last[cols].isna().sum().sum()))
