"""Forecasting models, baselines, and recursive multi-step predictors for DemandLens."""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from xgboost import XGBRegressor

from src.features import FEATURE_COLUMNS, build_lag_features, make_next_week_features


def _to_1d_float_array(history: pd.Series | np.ndarray | list[float]) -> np.ndarray:
    """Convert historical values into a non-empty 1D float64 NumPy array."""
    arr = np.asarray(history, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("history must contain at least one observation")
    return arr


def _resolve_dates(
    n_train: int,
    horizon: int,
    train_dates: pd.Series | pd.DatetimeIndex | list[pd.Timestamp] | None,
    future_dates: pd.Series | pd.DatetimeIndex | list[pd.Timestamp] | None,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Ensure train_dates and future_dates are aligned weekly DatetimeIndexes."""
    if train_dates is None:
        tr_idx = pd.date_range("2010-01-04", periods=n_train, freq="7D")
    else:
        tr_idx = pd.DatetimeIndex(pd.to_datetime(train_dates))
        if len(tr_idx) != n_train:
            raise ValueError("train_dates length must match history length")

    if future_dates is None:
        fut_idx = pd.date_range(tr_idx[-1] + pd.Timedelta(days=7), periods=horizon, freq="7D")
    else:
        fut_idx = pd.DatetimeIndex(pd.to_datetime(future_dates))
        if len(fut_idx) != horizon:
            raise ValueError("future_dates length must match horizon")
    return tr_idx, fut_idx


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


def predict_exp_smoothing(
    history: pd.Series | np.ndarray | list[float],
    horizon: int = 4,
    train_dates: pd.Series | pd.DatetimeIndex | None = None,
    future_dates: pd.Series | pd.DatetimeIndex | None = None,
) -> np.ndarray:
    """Forecast horizon future weeks using damped-trend or simple exponential smoothing."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    arr = _to_1d_float_array(history)
    if arr.size < 8 or np.allclose(arr, arr[0]):
        return predict_moving_avg_4w(arr, horizon=horizon)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = ExponentialSmoothing(
                arr,
                trend="add",
                damped_trend=True,
                initialization_method="estimated",
            ).fit(optimized=True)
            preds = np.asarray(fit.forecast(horizon), dtype=np.float64)
        except Exception:
            fit = SimpleExpSmoothing(arr, initialization_method="estimated").fit(optimized=True)
            preds = np.asarray(fit.forecast(horizon), dtype=np.float64)

    if not np.all(np.isfinite(preds)):
        return predict_moving_avg_4w(arr, horizon=horizon)
    return np.clip(preds, 0.0, None)


def forecast_recursive(
    estimator: object,
    history: pd.Series | np.ndarray | list[float],
    future_dates: pd.Series | pd.DatetimeIndex | list[pd.Timestamp],
) -> np.ndarray:
    """Predict one week at a time and feed each prediction into the next step's features."""
    buffer = list(_to_1d_float_array(history))
    preds: list[float] = []
    for next_dt in pd.to_datetime(future_dates):
        x_next = make_next_week_features(buffer, next_dt)
        y_hat = max(0.0, float(estimator.predict(x_next)[0]))
        preds.append(y_hat)
        buffer.append(y_hat)
    return np.asarray(preds, dtype=np.float64)


def _fit_feature_frame(
    history: np.ndarray,
    tr_idx: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build supervised (X, y) training matrices from past-only lag and calendar features."""
    df = pd.DataFrame({"week_start": tr_idx, "target": history})
    feat_df = build_lag_features(df, target_col="target", date_col="week_start", dropna=True)
    return feat_df[FEATURE_COLUMNS], feat_df["target"]


def predict_linear_regression(
    history: pd.Series | np.ndarray | list[float],
    horizon: int = 4,
    train_dates: pd.Series | pd.DatetimeIndex | None = None,
    future_dates: pd.Series | pd.DatetimeIndex | None = None,
) -> np.ndarray:
    """Fit LinearRegression on lag/rolling/calendar features and forecast recursively."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    arr = _to_1d_float_array(history)
    tr_idx, fut_idx = _resolve_dates(arr.size, horizon, train_dates, future_dates)

    if arr.size < 10:
        return predict_moving_avg_4w(arr, horizon=horizon)

    X_train, y_train = _fit_feature_frame(arr, tr_idx)
    if len(X_train) < 5:
        return predict_moving_avg_4w(arr, horizon=horizon)

    model = LinearRegression()
    model.fit(X_train, y_train)
    return forecast_recursive(model, arr, fut_idx)


def predict_xgboost(
    history: pd.Series | np.ndarray | list[float],
    horizon: int = 4,
    train_dates: pd.Series | pd.DatetimeIndex | None = None,
    future_dates: pd.Series | pd.DatetimeIndex | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Fit regularized XGBRegressor on lag/rolling/calendar features and forecast recursively."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    arr = _to_1d_float_array(history)
    tr_idx, fut_idx = _resolve_dates(arr.size, horizon, train_dates, future_dates)

    if arr.size < 10:
        return predict_moving_avg_4w(arr, horizon=horizon)

    X_train, y_train = _fit_feature_frame(arr, tr_idx)
    if len(X_train) < 5:
        return predict_moving_avg_4w(arr, horizon=horizon)

    model = XGBRegressor(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=random_state,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return forecast_recursive(model, arr, fut_idx)
