"""Empirical 80% prediction intervals and inventory reorder calculations."""

import numpy as np
import pandas as pd


def compute_residual_quantiles_80(
    backtest_actuals: pd.Series | np.ndarray | list[float],
    backtest_preds: pd.Series | np.ndarray | list[float],
    lower_q: float = 0.10,
    upper_q: float = 0.90,
) -> tuple[float, float]:
    """Return lower and upper residual quantiles (actual - pred) for an 80% interval."""
    actual = np.asarray(backtest_actuals, dtype=np.float64)
    pred = np.asarray(backtest_preds, dtype=np.float64)
    if actual.shape != pred.shape:
        raise ValueError("backtest_actuals and backtest_preds must have the same shape")
    if actual.size == 0:
        raise ValueError("backtest_actuals must not be empty")

    residuals = actual - pred
    return float(np.quantile(residuals, lower_q)), float(np.quantile(residuals, upper_q))


def apply_interval_80(
    preds: pd.Series | np.ndarray | list[float],
    q_low: float,
    q_high: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply backtest residual quantiles to point forecasts, clipped at 0."""
    pred = np.asarray(preds, dtype=np.float64)
    lower = np.clip(pred + q_low, 0.0, None)
    upper = np.maximum(lower, np.clip(pred + q_high, 0.0, None))
    return lower, upper


def compute_4week_shortfall_buffer(
    window_actuals: pd.Series | np.ndarray | list[float],
    window_preds: pd.Series | np.ndarray | list[float],
    quantile: float = 0.90,
) -> float:
    """Return the non-negative 90th-percentile 4-week backtest shortfall (actual - pred)."""
    actual = np.asarray(window_actuals, dtype=np.float64)
    pred = np.asarray(window_preds, dtype=np.float64)
    if actual.shape != pred.shape:
        raise ValueError("window_actuals and window_preds must have the same shape")
    if actual.size == 0:
        raise ValueError("window_actuals must not be empty")

    shortfalls = actual - pred
    return max(0.0, float(np.quantile(shortfalls, quantile)))


def compute_reorder_quantity(
    forecast_4w: float,
    shortfall_p90: float,
    current_stock: float,
) -> float:
    """Compute max(0, 4-week forecast + 90th-percentile 4-week shortfall - stock)."""
    if current_stock < 0:
        raise ValueError("current_stock cannot be negative")
    return max(0.0, float(forecast_4w) + float(shortfall_p90) - float(current_stock))
