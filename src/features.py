"""Past-only lag, rolling, and calendar feature engineering for DemandLens."""

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "lag_1",
    "lag_2",
    "lag_4",
    "rolling_mean_4",
    "rolling_std_4",
    "week_of_year",
    "month",
]


def build_lag_features(
    df: pd.DataFrame,
    target_col: str,
    date_col: str = "week_start",
    dropna: bool = True,
) -> pd.DataFrame:
    """Create strictly past-only lag, rolling, and calendar features sorted chronologically."""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)

    series = out[target_col].astype(float)
    shifted = series.shift(1)

    out["lag_1"] = shifted
    out["lag_2"] = series.shift(2)
    out["lag_4"] = series.shift(4)
    out["rolling_mean_4"] = shifted.rolling(window=4, min_periods=4).mean()
    out["rolling_std_4"] = shifted.rolling(window=4, min_periods=4).std(ddof=0)
    out["week_of_year"] = out[date_col].dt.isocalendar().week.astype("int64")
    out["month"] = out[date_col].dt.month.astype("int64")

    if dropna:
        out = out.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return out


def make_next_week_features(
    history: pd.Series | np.ndarray | list[float],
    next_date: pd.Timestamp | str,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame for `next_date` using only past `history`."""
    arr = np.asarray(history, dtype=np.float64).ravel()
    if arr.size < 4:
        raise ValueError("Need at least 4 historical weeks to build lag_4 and rolling features")

    ts = pd.Timestamp(next_date)
    last4 = arr[-4:]
    row = {
        "lag_1": float(arr[-1]),
        "lag_2": float(arr[-2]),
        "lag_4": float(arr[-4]),
        "rolling_mean_4": float(np.mean(last4)),
        "rolling_std_4": float(np.std(last4, ddof=0)),
        "week_of_year": int(ts.isocalendar().week),
        "month": int(ts.month),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
