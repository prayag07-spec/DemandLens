import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLUMNS, build_lag_features, make_next_week_features
from src.models import forecast_recursive


def test_build_lag_features_exact_values_and_sorting():
    weeks = pd.date_range("2020-01-06", periods=6, freq="7D")
    # Pass unsorted rows to confirm chronological sorting before lagging
    df = pd.DataFrame(
        {
            "week_start": [weeks[2], weeks[0], weeks[5], weeks[1], weeks[4], weeks[3]],
            "units": [30, 10, 60, 20, 50, 40],
        }
    )

    feat = build_lag_features(df, target_col="units", dropna=True)
    assert len(feat) == 2
    row0 = feat.iloc[0]  # week[4] (value 50): past 4 weeks are [10, 20, 30, 40]
    assert row0["lag_1"] == 40.0
    assert row0["lag_2"] == 30.0
    assert row0["lag_4"] == 10.0
    assert row0["rolling_mean_4"] == pytest.approx(25.0)
    assert row0["rolling_std_4"] == pytest.approx(np.std([10, 20, 30, 40], ddof=0))
    assert row0["week_of_year"] == int(weeks[4].isocalendar().week)
    assert row0["month"] == weeks[4].month


def test_no_future_or_current_target_leakage():
    weeks = pd.date_range("2020-01-06", periods=16, freq="7D")
    df_base = pd.DataFrame({"week_start": weeks, "units": np.arange(1, 17, dtype=float)})
    df_mut = df_base.copy()
    # Corrupt row 8 and all future rows 9..15
    df_mut.loc[8:, "units"] = 999999.0

    f_base = build_lag_features(df_base, target_col="units", dropna=False)
    f_mut = build_lag_features(df_mut, target_col="units", dropna=False)

    # Rows 0..8 (including row 8 itself!) must have identical features
    pd.testing.assert_frame_equal(
        f_base.iloc[:9][FEATURE_COLUMNS],
        f_mut.iloc[:9][FEATURE_COLUMNS],
    )


def test_make_next_week_features_and_recursive_step():
    class DoubleLag1Estimator:
        def predict(self, X):
            return 2.0 * X["lag_1"].to_numpy()

    history = [10.0, 10.0, 10.0, 10.0]
    future_dates = pd.date_range("2020-02-03", periods=4, freq="7D")

    x1 = make_next_week_features(history, future_dates[0])
    assert list(x1.columns) == FEATURE_COLUMNS
    assert x1.iloc[0]["lag_1"] == 10.0

    preds = forecast_recursive(DoubleLag1Estimator(), history, future_dates)
    assert np.allclose(preds, [20.0, 40.0, 80.0, 160.0])
