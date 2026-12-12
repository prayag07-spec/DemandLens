"""Evaluation metrics, training-only top-product selection, and rolling backtesting."""

from pathlib import Path
import inspect
import json
import sqlite3
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.models import predict_last_week, predict_moving_avg_4w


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


if __name__ == "__main__":
    report = export_small_processed_files()
    print(json.dumps(report, indent=2))
