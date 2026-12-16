"""Evaluation metrics for RUL prediction."""
import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """Asymmetric scoring function of the PHM08 challenge (Saxena et al., 2008).

    d = predicted - true. Late predictions (d > 0, the engine is believed to be
    healthier than it is) are penalised more heavily than early ones.
    Lower is better.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))
