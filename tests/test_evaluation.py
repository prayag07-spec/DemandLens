import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    compute_mae,
    compute_wape,
    evaluate_holdout_and_reorder,
    get_backtest_windows,
    run_rolling_backtest,
    select_best_model_name,
    select_top_products,
)
from src.models import (
    predict_exp_smoothing,
    predict_last_week,
    predict_linear_regression,
    predict_moving_avg_4w,
    predict_xgboost,
)


def test_compute_mae_and_wape():
    y_true = [100.0, 200.0, 300.0]
    y_pred = [110.0, 180.0, 330.0]
    # abs errors: 10, 20, 30 -> MAE = 20.0, WAPE = 60 / 600 = 0.1
    assert compute_mae(y_true, y_pred) == pytest.approx(20.0)
    assert compute_wape(y_true, y_pred) == pytest.approx(0.1)
    assert compute_wape([0.0, 0.0], [5.0, 10.0]) == 0.0


def test_baseline_predictors():
    history = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert np.allclose(predict_last_week(history, horizon=4), [50.0, 50.0, 50.0, 50.0])
    # Last 4 weeks: 20, 30, 40, 50 -> mean = 35.0
    assert np.allclose(predict_moving_avg_4w(history, horizon=4), [35.0, 35.0, 35.0, 35.0])

    with pytest.raises(ValueError):
        predict_last_week([])


def test_select_top_products_uses_only_pre_32_weeks():
    weeks = pd.date_range("2020-01-06", periods=40, freq="7D")
    rows = []
    for idx, wk in enumerate(weeks):
        # SKU_EARLY sells 10 units/week during first 8 weeks (before last 32 weeks)
        rows.append({"StockCode": "SKU_EARLY", "week_start": wk, "units": 10 if idx < 8 else 0})
        # SKU_LATE sells 0 units before last 32 weeks, then 1000 units/week inside last 32 weeks
        rows.append({"StockCode": "SKU_LATE", "week_start": wk, "units": 0 if idx < 8 else 1000})

    df = pd.DataFrame(rows)
    top1 = select_top_products(df, n=1, exclude_last_weeks=32)
    assert top1 == ["SKU_EARLY"]


def test_get_backtest_windows_leaves_last_8_weeks_untouched():
    weeks = pd.date_range("2009-12-07", periods=104, freq="7D")
    windows = get_backtest_windows(weeks, n_windows=6, horizon=4, holdout_weeks=8)

    assert len(windows) == 6
    assert windows[0] == (weeks[72], weeks[75])
    assert windows[-1] == (weeks[92], weeks[95])
    # Final 8 weeks (indices 96..103) must remain strictly after the last backtest window
    assert windows[-1][1] < weeks[96]


def test_run_rolling_backtest_no_future_leakage():
    weeks = pd.date_range("2020-01-06", periods=40, freq="7D")
    # 8 train + 24 backtest (6 x 4) + 8 holdout = 40 weeks
    # Make values increase by +1 each week so exact last-week predictions are known.
    values = np.arange(1, 41, dtype=float)
    df = pd.DataFrame({"week_start": weeks, "units": values})

    res = run_rolling_backtest(
        df,
        target_col="units",
        model_fn=predict_last_week,
        n_windows=6,
        horizon=4,
        holdout_weeks=8,
    )

    folds = res["folds"]
    assert list(folds["train_weeks"]) == [8, 12, 16, 20, 24, 28]
    # In fold 1, train ends at value 8; test actuals are 9, 10, 11, 12 -> errors are 1, 2, 3, 4 -> MAE 2.5
    assert folds.iloc[0]["mae"] == pytest.approx(2.5)
    assert res["overall_mae"] == pytest.approx(2.5)
    assert len(res["predictions"]) == 24


@pytest.mark.parametrize(
    "model_fn",
    [predict_exp_smoothing, predict_linear_regression, predict_xgboost],
)
def test_ml_and_smoothing_models_run_in_rolling_backtest(model_fn):
    weeks = pd.date_range("2020-01-06", periods=48, freq="7D")
    values = 50.0 + np.arange(48, dtype=float) * 1.5
    df = pd.DataFrame({"week_start": weeks, "units": values})

    res = run_rolling_backtest(
        df,
        target_col="units",
        model_fn=model_fn,
        n_windows=6,
        horizon=4,
        holdout_weeks=8,
    )
    assert len(res["predictions"]) == 24
    assert (res["predictions"]["predicted"] >= 0.0).all()
    assert res["overall_wape"] >= 0.0


def test_evaluate_holdout_and_reorder_end_to_end(tmp_path):
    weeks = pd.date_range("2020-01-06", periods=48, freq="7D")
    totals = pd.DataFrame(
        {
            "week_start": weeks.strftime("%Y-%m-%d"),
            "total_units": 100.0 + np.arange(48, dtype=float) * 2.0,
            "total_revenue_gbp": 200.0 + np.arange(48, dtype=float) * 4.0,
            "orders": 10,
        }
    )
    sku_df = pd.DataFrame(
        {
            "StockCode": "SKU1",
            "week_start": weeks.strftime("%Y-%m-%d"),
            "units": 20.0 + np.arange(48, dtype=float),
            "revenue": 40.0 + np.arange(48, dtype=float) * 2.0,
        }
    )
    meta = pd.DataFrame(
        {
            "StockCode": ["SKU1"],
            "total_units": [int(sku_df["units"].sum())],
            "total_revenue_gbp": [float(sku_df["revenue"].sum())],
            "train_units_pre32": [100],
            "Description": ["Sample SKU"],
        }
    )
    bt_summary = pd.DataFrame(
        {
            "target": ["weekly_total_units", "weekly_total_revenue_gbp", "top30_units_pooled"],
            "model": ["linear_regression", "linear_regression", "moving_avg_4w"],
            "overall_wape": [0.05, 0.05, 0.10],
            "overall_mae": [5.0, 10.0, 2.0],
        }
    )

    totals.to_csv(tmp_path / "weekly_totals.csv", index=False)
    sku_df.to_csv(tmp_path / "top30_weekly_units.csv", index=False)
    meta.to_csv(tmp_path / "top30_products.csv", index=False)
    bt_summary.to_csv(tmp_path / "model_backtest_summary.csv", index=False)

    assert select_best_model_name(bt_summary, "weekly_total_units") == "linear_regression"

    report = evaluate_holdout_and_reorder(data_dir=tmp_path)
    assert report["reorder_products"] == 1
    assert len(report["next_4_weeks"]) == 4

    ho_preds = pd.read_csv(tmp_path / "holdout_predictions.csv")
    # Last 8 weeks = 8 distinct holdout dates
    assert ho_preds["week_start"].nunique() == 8
    assert (tmp_path / "holdout_test_summary.csv").exists()
    assert (tmp_path / "next_4week_forecasts.csv").exists()
    assert (tmp_path / "reorder_table.csv").exists()
