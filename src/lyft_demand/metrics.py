"""Forecast error metrics."""

import numpy as np


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error, in percent.

    Total absolute error divided by total actual demand. Used instead of MAPE
    because many zone-hours have zero requests.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.abs(y_true - y_pred).sum() / y_true.sum() * 100)


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))
