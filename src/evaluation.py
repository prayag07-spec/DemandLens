"""Evaluation metrics, training-only top-product selection, and rolling backtesting."""

from pathlib import Path
import inspect
import json
import sqlite3
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.models import (
    predict_exp_smoothing,
    predict_last_week,
    predict_linear_regression,
    predict_moving_avg_4w,
    predict_xgboost,
)
from src.reorder import (
    apply_interval_80,
    compute_4week_shortfall_buffer,
    compute_reorder_quantity,
    compute_residual_quantiles_80,
)

MODEL_REGISTRY: dict[str, Callable[..., np.ndarray]] = {
    "last_week": predict_last_week,
    "moving_avg_4w": predict_moving_avg_4w,
    "exp_smoothing": predict_exp_smoothing,
    "linear_regression": predict_linear_regression,
    "xgboost": predict_xgboost,
}


def compute_mae(
    y_true: pd.Series | np.ndarray | list[float],
    y_pred: pd.Series | np.ndarray | list[float],
) -> float:
    """Return Mean Absolute Error between actuals and predictions."""
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if actual.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if actual.size == 0:
        return 0.0
    return float(np.mean(np.abs(actual - pred)))


def compute_wape(
    y_true: pd.Series | np.ndarray | list[float],
    y_pred: pd.Series | np.ndarray | list[float],
) -> float:
    """Return Weighted Absolute Percentage Error as a decimal ratio (0.0 if actuals sum to 0)."""
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if actual.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    denom = float(np.sum(np.abs(actual)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(np.abs(actual - pred)) / denom)


def select_top_products(
    weekly_df: pd.DataFrame,
    n: int = 30,
    exclude_last_weeks: int = 32,
) -> list[str]:
    """Select top `n` StockCodes by net units using only weeks before the last `exclude_last_weeks`."""
    weeks = sorted(pd.to_datetime(weekly_df["week_start"]).unique())
    if exclude_last_weeks >= len(weeks):
        raise ValueError("exclude_last_weeks must be smaller than total number of weeks")

    cutoff_weeks = weeks[:-exclude_last_weeks] if exclude_last_weeks > 0 else weeks
    train_df = weekly_df[pd.to_datetime(weekly_df["week_start"]).isin(cutoff_weeks)]

    ranked = (
        train_df.groupby("StockCode", as_index=False)["units"]
        .sum()
        .sort_values(["units", "StockCode"], ascending=[False, True])
    )
    return ranked["StockCode"].head(n).tolist()


def get_backtest_windows(
    weeks: list[pd.Timestamp] | pd.DatetimeIndex,
    n_windows: int = 6,
    horizon: int = 4,
    holdout_weeks: int = 8,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return (window_start, window_end) inclusive bounds for n_windows ending before holdout_weeks."""
    ordered = sorted(pd.to_datetime(weeks))
    required = n_windows * horizon + holdout_weeks
    if len(ordered) <= required:
        raise ValueError(
            f"Need more than {required} weeks for {n_windows}x{horizon} backtest + {holdout_weeks} holdout; got {len(ordered)}"
        )

    backtest_end_idx = len(ordered) - holdout_weeks
    backtest_start_idx = backtest_end_idx - n_windows * horizon
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for idx in range(backtest_start_idx, backtest_end_idx, horizon):
        windows.append((ordered[idx], ordered[idx + horizon - 1]))
    return windows


def run_rolling_backtest(
    series_df: pd.DataFrame,
    target_col: str,
    model_fn: Callable[[np.ndarray, int], np.ndarray],
    all_weeks: list[pd.Timestamp] | pd.DatetimeIndex | None = None,
    n_windows: int = 6,
    horizon: int = 4,
    holdout_weeks: int = 8,
) -> dict[str, Any]:
    """Run expanding-window rolling backtests without shuffling or touching the final holdout."""
    df = series_df.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values("week_start").reset_index(drop=True)

    weeks_ref = sorted(pd.to_datetime(all_weeks)) if all_weeks is not None else sorted(df["week_start"].unique())
    windows = get_backtest_windows(
        weeks_ref,
        n_windows=n_windows,
        horizon=horizon,
        holdout_weeks=holdout_weeks,
    )

    fold_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for fold_idx, (win_start, win_end) in enumerate(windows, start=1):
        train_df = df[df["week_start"] < win_start]
        test_df = df[(df["week_start"] >= win_start) & (df["week_start"] <= win_end)]
        if train_df.empty or len(test_df) != horizon:
            raise ValueError(
                f"Fold {fold_idx} ({win_start.date()}..{win_end.date()}) missing history or horizon rows"
            )

        y_train = train_df[target_col].to_numpy(dtype=np.float64)
        y_true = test_df[target_col].to_numpy(dtype=np.float64)
        params = inspect.signature(model_fn).parameters
        if "train_dates" in params and "future_dates" in params:
            y_pred = np.asarray(
                model_fn(
                    y_train,
                    horizon,
                    train_dates=train_df["week_start"],
                    future_dates=test_df["week_start"],
                ),
                dtype=np.float64,
            )
        else:
            y_pred = np.asarray(model_fn(y_train, horizon), dtype=np.float64)

        fold_rows.append(
            {
                "fold": fold_idx,
                "window_start": win_start.strftime("%Y-%m-%d"),
                "window_end": win_end.strftime("%Y-%m-%d"),
                "train_weeks": len(train_df),
                "wape": compute_wape(y_true, y_pred),
                "mae": compute_mae(y_true, y_pred),
            }
        )
        for wk, actual, pred in zip(test_df["week_start"], y_true, y_pred):
            pred_rows.append(
                {
                    "fold": fold_idx,
                    "week_start": wk.strftime("%Y-%m-%d"),
                    "actual": float(actual),
                    "predicted": float(pred),
                }
            )

    preds_df = pd.DataFrame(pred_rows)
    return {
        "overall_wape": compute_wape(preds_df["actual"], preds_df["predicted"]),
        "overall_mae": compute_mae(preds_df["actual"], preds_df["predicted"]),
        "folds": pd.DataFrame(fold_rows),
        "predictions": preds_df,
    }


def export_small_processed_files(
    db_path: Path | str = Path("data/processed/demandlens.db"),
    out_dir: Path | str = Path("data/processed"),
) -> dict[str, Any]:
    """Export lightweight summary CSV/JSON files and baseline backtest scores for the app."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        weekly = pd.read_sql("SELECT StockCode, week_start, units, revenue FROM weekly_sales", conn)
        descriptions = pd.read_sql(
            "SELECT StockCode, MAX(Description) AS Description FROM sales WHERE Description IS NOT NULL GROUP BY StockCode",
            conn,
        )
        sales_dates = pd.read_sql("SELECT Invoice, InvoiceDate FROM sales", conn)
    finally:
        conn.close()

    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    all_weeks = sorted(weekly["week_start"].unique())
    first_week, last_week = all_weeks[0], all_weeks[-1]

    sales_dates["InvoiceDate"] = pd.to_datetime(sales_dates["InvoiceDate"])
    sales_dates["week_start"] = (
        sales_dates["InvoiceDate"].dt.normalize()
        - pd.to_timedelta(sales_dates["InvoiceDate"].dt.day_of_week, unit="D")
    )
    sales_complete = sales_dates[
        (sales_dates["week_start"] >= first_week) & (sales_dates["week_start"] <= last_week)
    ]
    weekly_orders = (
        sales_complete.groupby("week_start", as_index=False)["Invoice"]
        .nunique()
        .rename(columns={"Invoice": "orders"})
    )

    weekly_totals = (
        weekly.groupby("week_start", as_index=False)
        .agg(total_units=("units", "sum"), total_revenue_gbp=("revenue", "sum"))
        .merge(weekly_orders, on="week_start", how="left")
    )
    weekly_totals["orders"] = weekly_totals["orders"].fillna(0).astype("int64")
    weekly_totals["total_revenue_gbp"] = weekly_totals["total_revenue_gbp"].round(2)
    weekly_totals = weekly_totals.sort_values("week_start").reset_index(drop=True)

    top30_codes = select_top_products(weekly, n=30, exclude_last_weeks=32)
    cutoff_weeks = all_weeks[:-32]
    train_units = (
        weekly[weekly["week_start"].isin(cutoff_weeks) & weekly["StockCode"].isin(top30_codes)]
        .groupby("StockCode", as_index=False)["units"]
        .sum()
        .rename(columns={"units": "train_units_pre32"})
    )
    top30_weekly = weekly[weekly["StockCode"].isin(top30_codes)].copy()
    top30_meta = (
        top30_weekly.groupby("StockCode", as_index=False)
        .agg(total_units=("units", "sum"), total_revenue_gbp=("revenue", "sum"))
        .merge(train_units, on="StockCode", how="left")
        .merge(descriptions, on="StockCode", how="left")
        .sort_values("train_units_pre32", ascending=False)
        .reset_index(drop=True)
    )
    top30_meta["total_revenue_gbp"] = top30_meta["total_revenue_gbp"].round(2)

    kpis = {
        "net_revenue_gbp": round(float(weekly_totals["total_revenue_gbp"].sum()), 2),
        "total_orders": int(sales_complete["Invoice"].nunique()),
        "net_units": int(weekly_totals["total_units"].sum()),
        "complete_weeks": int(len(weekly_totals)),
        "active_products": int(weekly["StockCode"].nunique()),
        "first_complete_week": first_week.strftime("%Y-%m-%d"),
        "last_complete_week": last_week.strftime("%Y-%m-%d"),
    }

    weekly_totals_out = weekly_totals.copy()
    weekly_totals_out["week_start"] = weekly_totals_out["week_start"].dt.strftime("%Y-%m-%d")
    weekly_totals_out.to_csv(out / "weekly_totals.csv", index=False)

    top30_weekly_out = top30_weekly.sort_values(["StockCode", "week_start"]).copy()
    top30_weekly_out["week_start"] = top30_weekly_out["week_start"].dt.strftime("%Y-%m-%d")
    top30_weekly_out["revenue"] = top30_weekly_out["revenue"].round(2)
    top30_weekly_out.to_csv(out / "top30_weekly_units.csv", index=False)

    top30_meta.to_csv(out / "top30_products.csv", index=False)
    (out / "overview_kpis.json").write_text(json.dumps(kpis, indent=2), encoding="utf-8")

    # Run baseline rolling backtests (6 x 4-week windows before the untouched last 8 weeks)
    baselines = {
        "last_week": predict_last_week,
        "moving_avg_4w": predict_moving_avg_4w,
    }
    summary_rows: list[dict[str, Any]] = []
    sku_rows: list[dict[str, Any]] = []
    desc_map = dict(zip(top30_meta["StockCode"], top30_meta["Description"].fillna("Unknown")))

    for model_name, model_fn in baselines.items():
        for target_name, col in [
            ("weekly_total_units", "total_units"),
            ("weekly_total_revenue_gbp", "total_revenue_gbp"),
        ]:
            res = run_rolling_backtest(weekly_totals, col, model_fn, all_weeks=all_weeks)
            summary_rows.append(
                {
                    "target": target_name,
                    "model": model_name,
                    "overall_wape": round(res["overall_wape"], 6),
                    "overall_mae": round(res["overall_mae"], 2),
                }
            )

        pooled_actuals: list[np.ndarray] = []
        pooled_preds: list[np.ndarray] = []
        sku_wapes: list[float] = []
        sku_maes: list[float] = []
        for sku in top30_codes:
            sku_df = top30_weekly[top30_weekly["StockCode"] == sku]
            res = run_rolling_backtest(sku_df, "units", model_fn, all_weeks=all_weeks)
            pooled_actuals.append(res["predictions"]["actual"].to_numpy())
            pooled_preds.append(res["predictions"]["predicted"].to_numpy())
            sku_wapes.append(res["overall_wape"])
            sku_maes.append(res["overall_mae"])
            sku_rows.append(
                {
                    "StockCode": sku,
                    "Description": desc_map.get(sku, "Unknown"),
                    "model": model_name,
                    "wape": round(res["overall_wape"], 6),
                    "mae": round(res["overall_mae"], 2),
                }
            )

        all_actual = np.concatenate(pooled_actuals)
        all_pred = np.concatenate(pooled_preds)
        summary_rows.append(
            {
                "target": "top30_units_pooled",
                "model": model_name,
                "overall_wape": round(compute_wape(all_actual, all_pred), 6),
                "overall_mae": round(compute_mae(all_actual, all_pred), 2),
            }
        )
        summary_rows.append(
            {
                "target": "top30_units_mean_across_skus",
                "model": model_name,
                "overall_wape": round(float(np.mean(sku_wapes)), 6),
                "overall_mae": round(float(np.mean(sku_maes)), 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "baseline_backtest_summary.csv", index=False)
    pd.DataFrame(sku_rows).to_csv(out / "baseline_top30_per_product.csv", index=False)

    return {
        "kpis": kpis,
        "top30_count": len(top30_codes),
        "baseline_summary": summary_rows,
    }


def select_best_model_name(backtest_summary: pd.DataFrame, target_name: str) -> str:
    """Return the model name with the lowest overall backtest WAPE for `target_name`."""
    sub = backtest_summary[backtest_summary["target"] == target_name]
    if sub.empty:
        raise ValueError(f"Target {target_name!r} not found in backtest summary")
    return str(sub.sort_values("overall_wape", ascending=True).iloc[0]["model"])


def _call_model_fn(
    model_fn: Callable[..., np.ndarray],
    y_train: np.ndarray,
    horizon: int,
    train_dates: pd.Series | pd.DatetimeIndex,
    future_dates: pd.DatetimeIndex,
) -> np.ndarray:
    """Invoke a model function passing date arguments only if its signature accepts them."""
    params = inspect.signature(model_fn).parameters
    if "train_dates" in params and "future_dates" in params:
        return np.asarray(
            model_fn(y_train, horizon, train_dates=train_dates, future_dates=future_dates),
            dtype=np.float64,
        )
    return np.asarray(model_fn(y_train, horizon), dtype=np.float64)


def _evaluate_aggregate_holdout(
    weekly_totals: pd.DataFrame,
    target_name: str,
    col: str,
    best_model: str,
    all_weeks: list[pd.Timestamp],
    next_4_dates: pd.DatetimeIndex,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """Run one-time 8-week holdout and forward 4-week forecast for an aggregate target."""
    best_fn = MODEL_REGISTRY[best_model]
    bt_best = run_rolling_backtest(
        weekly_totals, col, best_fn, all_weeks=all_weeks, n_windows=6, horizon=4, holdout_weeks=8
    )
    q_low, q_high = compute_residual_quantiles_80(
        bt_best["predictions"]["actual"], bt_best["predictions"]["predicted"]
    )

    summary_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    models_to_eval = list(dict.fromkeys([best_model, "last_week", "moving_avg_4w"]))

    for m_name in models_to_eval:
        ho = run_rolling_backtest(
            weekly_totals,
            col,
            MODEL_REGISTRY[m_name],
            all_weeks=all_weeks,
            n_windows=2,
            horizon=4,
            holdout_weeks=0,
        )
        ho_df = ho["predictions"].copy()
        lower, upper = apply_interval_80(ho_df["predicted"], q_low, q_high)
        ho_df["lower_80"] = np.round(lower, 2)
        ho_df["upper_80"] = np.round(upper, 2)
        ho_df["target"] = target_name
        ho_df["StockCode"] = "ALL"
        ho_df["model"] = m_name
        ho_df["is_best_backtest"] = m_name == best_model
        pred_frames.append(ho_df)

        coverage = float(
            ((ho_df["actual"] >= ho_df["lower_80"]) & (ho_df["actual"] <= ho_df["upper_80"])).mean()
        )
        summary_rows.append(
            {
                "target": target_name,
                "model": m_name,
                "is_best_backtest": m_name == best_model,
                "holdout_wape": round(ho["overall_wape"], 6),
                "holdout_mae": round(ho["overall_mae"], 2),
                "interval_80_coverage": round(coverage, 4) if m_name == best_model else None,
            }
        )

    full_sorted = weekly_totals.sort_values("week_start")
    fut_preds = _call_model_fn(
        best_fn,
        full_sorted[col].to_numpy(dtype=np.float64),
        4,
        full_sorted["week_start"],
        next_4_dates,
    )
    fut_low, fut_high = apply_interval_80(fut_preds, q_low, q_high)
    next_df = pd.DataFrame(
        {
            "target": target_name,
            "StockCode": "ALL",
            "model": best_model,
            "week_start": next_4_dates.strftime("%Y-%m-%d"),
            "predicted": np.round(fut_preds, 2),
            "lower_80": np.round(fut_low, 2),
            "upper_80": np.round(fut_high, 2),
        }
    )
    return summary_rows, pd.concat(pred_frames, ignore_index=True), next_df


def evaluate_holdout_and_reorder(
    data_dir: Path | str = Path("data/processed"),
) -> dict[str, Any]:
    """Evaluate backtest winners once on the untouched 8-week holdout and compute reorder outputs."""
    base = Path(data_dir)
    weekly_totals = pd.read_csv(base / "weekly_totals.csv", parse_dates=["week_start"])
    top30_weekly = pd.read_csv(base / "top30_weekly_units.csv", parse_dates=["week_start"])
    top30_meta = pd.read_csv(base / "top30_products.csv")
    bt_summary = pd.read_csv(base / "model_backtest_summary.csv")

    all_weeks = sorted(weekly_totals["week_start"].unique())
    next_4_dates = pd.date_range(all_weeks[-1] + pd.Timedelta(days=7), periods=4, freq="7D")
    top30_codes = top30_meta["StockCode"].tolist()
    desc_map = dict(zip(top30_meta["StockCode"], top30_meta["Description"].fillna("Unknown")))

    summary_rows: list[dict[str, Any]] = []
    holdout_frames: list[pd.DataFrame] = []
    next_frames: list[pd.DataFrame] = []

    for tgt, col in [
        ("weekly_total_units", "total_units"),
        ("weekly_total_revenue_gbp", "total_revenue_gbp"),
    ]:
        best_name = select_best_model_name(bt_summary, tgt)
        s_rows, ho_df, nxt_df = _evaluate_aggregate_holdout(
            weekly_totals, tgt, col, best_name, all_weeks, next_4_dates
        )
        summary_rows.extend(s_rows)
        holdout_frames.append(ho_df)
        next_frames.append(nxt_df)

    # Top-30 products: select winner strictly from model_backtest_summary.csv
    best_sku_model = select_best_model_name(bt_summary, "top30_units_pooled")
    sku_models_to_eval = list(dict.fromkeys([best_sku_model, "last_week", "moving_avg_4w"]))
    reorder_rows: list[dict[str, Any]] = []

    # Precompute per-SKU backtest residual intervals and 4-week shortfalls using the winning SKU model
    sku_intervals: dict[str, tuple[float, float]] = {}
    for sku in top30_codes:
        sku_df = top30_weekly[top30_weekly["StockCode"] == sku].sort_values("week_start")
        bt_res = run_rolling_backtest(
            sku_df,
            "units",
            MODEL_REGISTRY[best_sku_model],
            all_weeks=all_weeks,
            n_windows=6,
            horizon=4,
            holdout_weeks=8,
        )
        bt_preds = bt_res["predictions"]
        q_low, q_high = compute_residual_quantiles_80(bt_preds["actual"], bt_preds["predicted"])
        sku_intervals[sku] = (q_low, q_high)

        win_sums = bt_preds.groupby("fold", as_index=False)[["actual", "predicted"]].sum()
        shortfall_p90 = compute_4week_shortfall_buffer(
            win_sums["actual"], win_sums["predicted"], quantile=0.90
        )

        fut_preds = _call_model_fn(
            MODEL_REGISTRY[best_sku_model],
            sku_df["units"].to_numpy(dtype=np.float64),
            4,
            sku_df["week_start"],
            next_4_dates,
        )
        fut_low, fut_high = apply_interval_80(fut_preds, q_low, q_high)
        next_frames.append(
            pd.DataFrame(
                {
                    "target": "top30_units",
                    "StockCode": sku,
                    "model": best_sku_model,
                    "week_start": next_4_dates.strftime("%Y-%m-%d"),
                    "predicted": np.round(fut_preds, 2),
                    "lower_80": np.round(fut_low, 2),
                    "upper_80": np.round(fut_high, 2),
                }
            )
        )

        forecast_4w = float(np.sum(fut_preds))
        reorder_rows.append(
            {
                "StockCode": sku,
                "Description": desc_map.get(sku, "Unknown"),
                "model_used": best_sku_model,
                "forecast_4w_units": round(forecast_4w, 2),
                "lower_4w_units": round(float(np.sum(fut_low)), 2),
                "upper_4w_units": round(float(np.sum(fut_high)), 2),
                "shortfall_p90": round(shortfall_p90, 2),
                "recommended_order_at_0_stock": round(
                    compute_reorder_quantity(forecast_4w, shortfall_p90, 0.0), 2
                ),
                "backtest_wape": round(bt_res["overall_wape"], 6),
                "backtest_mae": round(bt_res["overall_mae"], 2),
            }
        )

    for m_name in sku_models_to_eval:
        pooled_actual: list[np.ndarray] = []
        pooled_pred: list[np.ndarray] = []
        pooled_low: list[np.ndarray] = []
        pooled_high: list[np.ndarray] = []
        sku_wapes: list[float] = []
        sku_maes: list[float] = []

        for sku in top30_codes:
            sku_df = top30_weekly[top30_weekly["StockCode"] == sku]
            ho = run_rolling_backtest(
                sku_df,
                "units",
                MODEL_REGISTRY[m_name],
                all_weeks=all_weeks,
                n_windows=2,
                horizon=4,
                holdout_weeks=0,
            )
            ho_df = ho["predictions"].copy()
            q_low, q_high = sku_intervals[sku]
            low, high = apply_interval_80(ho_df["predicted"], q_low, q_high)
            ho_df["lower_80"] = np.round(low, 2)
            ho_df["upper_80"] = np.round(high, 2)
            ho_df["target"] = "top30_units"
            ho_df["StockCode"] = sku
            ho_df["model"] = m_name
            ho_df["is_best_backtest"] = m_name == best_sku_model
            holdout_frames.append(ho_df)

            pooled_actual.append(ho_df["actual"].to_numpy())
            pooled_pred.append(ho_df["predicted"].to_numpy())
            pooled_low.append(ho_df["lower_80"].to_numpy())
            pooled_high.append(ho_df["upper_80"].to_numpy())
            sku_wapes.append(ho["overall_wape"])
            sku_maes.append(ho["overall_mae"])

        act_arr = np.concatenate(pooled_actual)
        prd_arr = np.concatenate(pooled_pred)
        low_arr = np.concatenate(pooled_low)
        high_arr = np.concatenate(pooled_high)
        cov = float(((act_arr >= low_arr) & (act_arr <= high_arr)).mean())

        summary_rows.append(
            {
                "target": "top30_units_pooled",
                "model": m_name,
                "is_best_backtest": m_name == best_sku_model,
                "holdout_wape": round(compute_wape(act_arr, prd_arr), 6),
                "holdout_mae": round(compute_mae(act_arr, prd_arr), 2),
                "interval_80_coverage": round(cov, 4) if m_name == best_sku_model else None,
            }
        )
        summary_rows.append(
            {
                "target": "top30_units_mean_across_skus",
                "model": m_name,
                "is_best_backtest": m_name == best_sku_model,
                "holdout_wape": round(float(np.mean(sku_wapes)), 6),
                "holdout_mae": round(float(np.mean(sku_maes)), 2),
                "interval_80_coverage": round(cov, 4) if m_name == best_sku_model else None,
            }
        )

    holdout_summary_df = pd.DataFrame(summary_rows)
    holdout_preds_df = pd.concat(holdout_frames, ignore_index=True)
    next_4_df = pd.concat(next_frames, ignore_index=True)
    reorder_df = pd.DataFrame(reorder_rows).sort_values("forecast_4w_units", ascending=False).reset_index(drop=True)

    holdout_summary_df.to_csv(base / "holdout_test_summary.csv", index=False)
    holdout_preds_df.to_csv(base / "holdout_predictions.csv", index=False)
    next_4_df.to_csv(base / "next_4week_forecasts.csv", index=False)
    reorder_df.to_csv(base / "reorder_table.csv", index=False)

    return {
        "holdout_summary": summary_rows,
        "next_4_weeks": next_4_dates.strftime("%Y-%m-%d").tolist(),
        "reorder_products": len(reorder_df),
    }


if __name__ == "__main__":
    report = export_small_processed_files()
    print(json.dumps(report, indent=2))
