"""Guards against data leakage: features at cycle t must only depend on cycles <= t."""
import numpy as np
import pytest

from src.data import load_train, RUL_CAP
from src.features import add_features, feature_columns, KEEP_SENSORS


@pytest.fixture(scope="module")
def train():
    return load_train()


def test_rul_labels(train):
    assert train["RUL"].max() == RUL_CAP
    last = train.sort_values(["unit", "cycle"]).groupby("unit").tail(1)
    assert (last["RUL"] == 0).all()  # every training engine runs to failure


@pytest.mark.parametrize("unit", [1, 37, 88])
def test_no_future_leakage(train, unit):
    u = train[train.unit == unit]
    full = add_features(u)
    truncated = add_features(u.iloc[:15])  # includes the baseline-warm-up region (cycles <= 20)
    cols = [c for c in feature_columns(full) if c != "cycle" and c not in KEEP_SENSORS]
    assert np.allclose(full.iloc[:15][cols].values, truncated[cols].values)
