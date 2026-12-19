"""Load NASA C-MAPSS (FD001) turbofan data and attach Remaining Useful Life (RUL) labels."""
from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# RUL is capped: early in an engine's life, degradation is not yet visible, so
# predicting "exactly 250 cycles left" vs "200" is noise. 125 is the common
# convention in the C-MAPSS literature.

RUL_CAP = 125


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLS)


def load_train(subset: str = "FD001", cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Training engines run to failure, so RUL = (last cycle of the unit) - (current cycle)."""
    df = _read(RAW_DIR / f"train_{subset}.txt")
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    if cap is not None:
        df["RUL"] = df["RUL"].clip(upper=cap)
    return df


def load_test(subset: str = "FD001", cap: int | None = RUL_CAP) -> tuple[pd.DataFrame, pd.Series]:
    """Test engines are cut off before failure; true RUL at the cut-off comes from RUL_FDxxx.txt.

    Returns (full test sequences, true RUL per unit at its last observed cycle).
    """
    df = _read(RAW_DIR / f"test_{subset}.txt")
    rul = pd.read_csv(RAW_DIR / f"RUL_{subset}.txt", header=None, names=["RUL"])
    rul.index = rul.index + 1  # units are 1-indexed
    rul.index.name = "unit"
    y = rul["RUL"]
    if cap is not None:
        y = y.clip(upper=cap)
    return df, y
