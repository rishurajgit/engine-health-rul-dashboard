"""Evaluation metrics for RUL prediction."""
import numpy as np


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def nasa_score(y_true, y_pred) -> float:
    """Asymmetric scoring function from the PHM08 challenge (lower is better).

    Late predictions (pred > true, d > 0) are penalised more than early ones, because
    over-estimating remaining life means an engine may fail before maintenance happens.
    """
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def summarise(y_true, y_pred) -> dict:
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred), "NASA_score": nasa_score(y_true, y_pred)}
