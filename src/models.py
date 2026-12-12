"""Forecasting models and baseline predictors for DemandLens."""

import numpy as np
import pandas as pd


def _to_1d_float_array(history: pd.Series | np.ndarray | list[float]) -> np.ndarray:
    """Convert historical values into a non-empty 1D float64 NumPy array."""
    arr = np.asarray(history, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("history must contain at least one observation")
    return arr


def predict_last_week(
    history: pd.Series | np.ndarray | list[float],
    horizon: int = 4,
) -> np.ndarray:
    """Forecast horizon future weeks using the most recent observed week's value."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    arr = _to_1d_float_array(history)
    last_val = max(0.0, float(arr[-1]))
    return np.full(horizon, last_val, dtype=np.float64)


def predict_moving_avg_4w(
    history: pd.Series | np.ndarray | list[float],
    horizon: int = 4,
    window: int = 4,
) -> np.ndarray:
    """Forecast horizon future weeks using the mean of the last `window` weeks."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if window <= 0:
        raise ValueError("window must be positive")
    arr = _to_1d_float_array(history)
    recent = arr[-window:]
    avg_val = max(0.0, float(np.mean(recent)))
    return np.full(horizon, avg_val, dtype=np.float64)
