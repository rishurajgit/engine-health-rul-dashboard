import numpy as np
from src.metrics import rmse, mae, nasa_score


def test_perfect_prediction():
    y = np.array([10, 50, 100])
    assert rmse(y, y) == 0 and mae(y, y) == 0 and nasa_score(y, y) == 0


def test_late_predictions_penalised_more_than_early():
    y = np.array([50.0])
    assert nasa_score(y, y + 10) > nasa_score(y, y - 10)


def test_known_values():
    assert np.isclose(rmse([0, 0], [3, 4]), np.sqrt(12.5))
    assert np.isclose(mae([0, 0], [3, 4]), 3.5)
