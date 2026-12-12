"""Data loading, cleaning, weekly aggregation, and SQLite export for DemandLens."""

from pathlib import Path
import json
import sqlite3
from typing import Any

import pandas as pd

DEFAULT_RAW_EXCEL_PATH = Path("data/raw/online_retail_II.xlsx")
DEFAULT_SQLITE_PATH = Path("data/processed/demandlens.db")

NON_PRODUCT_CODES: frozenset[str] = frozenset(
    {
        "POST",
        "DOT",
        "M",
        "C2",
        "D",
        "S",
        "BANK CHARGES",
        "ADJUST",
        "ADJUST2",
        "AMAZONFEE",
        "CRUK",
        "B",
        "TEST001",
        "TEST002",
        "C3",
        "GIFT",
        "GIFT_0001_10",
        "GIFT_0001_20",
        "GIFT_0001_30",
        "GIFT_0001_40",
        "GIFT_0001_50",
        "GIFT_0001_60",
        "GIFT_0001_70",
        "GIFT_0001_80",
        "GIFT_0001_90",
    }
)


def load_raw_sheets(excel_path: Path | str = DEFAULT_RAW_EXCEL_PATH) -> dict[str, pd.DataFrame]:
    """Load all sheets from the raw UCI Online Retail II Excel workbook."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    return pd.read_excel(path, sheet_name=None, engine="openpyxl")


def _sort_for_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Sort a DataFrame deterministically across all columns for equality checks."""
    return df.sort_values(list(df.columns), na_position="last").reset_index(drop=True)


def merge_sheets_remove_overlap(
    sheets: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge chronological sheets and remove overlapping date-window duplicates."""
    ordered = sorted(sheets.values(), key=lambda frame: frame["InvoiceDate"].min())
    if len(ordered) == 1:
        merged = ordered[0].copy().reset_index(drop=True)
        return merged, {
            "raw_rows": len(merged),
            "overlap_rows_removed": 0,
            "overlap_identical": True,
            "merged_rows": len(merged),
        }

    raw_rows = sum(len(df) for df in ordered)
    cleaned_parts: list[pd.DataFrame] = []
    overlap_removed = 0
    overlap_identical = True

    for idx, current in enumerate(ordered):
        if idx == len(ordered) - 1:
            cleaned_parts.append(current)
            continue

        nxt = ordered[idx + 1]
        ov_start = max(current["InvoiceDate"].min(), nxt["InvoiceDate"].min())
        ov_end = min(current["InvoiceDate"].max(), nxt["InvoiceDate"].max())

        if ov_start <= ov_end:
            ov_cur = current[
                (current["InvoiceDate"] >= ov_start) & (current["InvoiceDate"] <= ov_end)
            ]
            ov_nxt = nxt[(nxt["InvoiceDate"] >= ov_start) & (nxt["InvoiceDate"] <= ov_end)]
            if not _sort_for_comparison(ov_cur).equals(_sort_for_comparison(ov_nxt)):
                overlap_identical = False

            keep = current[current["InvoiceDate"] < ov_start]
            overlap_removed += len(current) - len(keep)
            cleaned_parts.append(keep)
        else:
            cleaned_parts.append(current)

    merged = pd.concat(cleaned_parts, ignore_index=True)
    log = {
        "raw_rows": int(raw_rows),
        "overlap_rows_removed": int(overlap_removed),
        "overlap_identical": bool(overlap_identical),
        "merged_rows": int(len(merged)),
    }
    return merged, log


def _normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Invoice, StockCode (strip + uppercase), Description, Country, and Customer ID."""
    out = df.copy()
    out["Invoice"] = out["Invoice"].astype(str).str.strip()
    out["StockCode"] = out["StockCode"].astype(str).str.strip().str.upper()
    if "Description" in out.columns:
        desc = out["Description"].where(out["Description"].isna(), out["Description"].astype(str).str.strip())
        out["Description"] = desc
    if "Country" in out.columns:
        out["Country"] = out["Country"].astype(str).str.strip()
    if "Customer ID" in out.columns:
        out["Customer ID"] = pd.to_numeric(out["Customer ID"], errors="coerce").astype("Int64")
    return out


def clean_transactions(
    df: pd.DataFrame,
    large_order_qty_threshold: int = 5000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean merged transactions, separate cancellations, and log all filtering steps."""
    work = _normalize_text_columns(df)
    input_rows = len(work)

    non_product_mask = work["StockCode"].isin(NON_PRODUCT_CODES)
    removed_non_product = int(non_product_mask.sum())
    work = work[~non_product_mask].copy()

    work["is_cancellation"] = work["Invoice"].str.startswith("C")

    bad_price_mask = work["Price"].isna() | (work["Price"] <= 0)
    removed_non_positive_price = int(bad_price_mask.sum())
    work = work[~bad_price_mask].copy()

    bad_qty_mask = (~work["is_cancellation"]) & (work["Quantity"].isna() | (work["Quantity"] <= 0))
    removed_non_cancel_non_positive_qty = int(bad_qty_mask.sum())
    work = work[~bad_qty_mask].copy()

    work["Revenue"] = work["Quantity"] * work["Price"]

    large_mask = work["Quantity"].abs() >= large_order_qty_threshold
    large_orders = work.loc[
        large_mask,
        ["Invoice", "StockCode", "Description", "Quantity", "Price", "Revenue", "InvoiceDate", "is_cancellation"],
    ].sort_values("Quantity", key=lambda s: s.abs(), ascending=False)

    cancellations = work[work["is_cancellation"]].copy().reset_index(drop=True)
    sales = work[~work["is_cancellation"]].copy().reset_index(drop=True)

    log = {
        "input_rows": int(input_rows),
        "removed_non_product": removed_non_product,
        "removed_non_positive_price": removed_non_positive_price,
        "removed_non_cancel_non_positive_qty": removed_non_cancel_non_positive_qty,
        "total_removed_cleaning": removed_non_product + removed_non_positive_price + removed_non_cancel_non_positive_qty,
        "sales_rows": int(len(sales)),
        "cancellation_rows": int(len(cancellations)),
        "sales_missing_customer_id": int(sales["Customer ID"].isna().sum()) if "Customer ID" in sales.columns else 0,
        "large_order_threshold_qty": int(large_order_qty_threshold),
        "large_order_count": int(len(large_orders)),
        "large_orders_sample": large_orders.head(10).to_dict(orient="records"),
    }
    return sales, cancellations, log


def _complete_week_bounds(dates: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return Monday start dates for the first and last complete Monday-Sunday weeks."""
    min_day = dates.min().normalize()
    max_day = dates.max().normalize()

    days_to_first_monday = (7 - min_day.weekday()) % 7
    first_complete = min_day + pd.Timedelta(days=days_to_first_monday)

    max_week_monday = max_day - pd.Timedelta(days=max_day.weekday())
    last_complete = max_week_monday if max_day.weekday() == 6 else max_week_monday - pd.Timedelta(days=7)
    return first_complete, last_complete


def build_weekly_product_sales(
    sales: pd.DataFrame,
    cancellations: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate Monday-Sunday net units and revenue per StockCode for complete weeks."""
    frames = [sales]
    if cancellations is not None and not cancellations.empty:
        frames.append(cancellations)
    combined = pd.concat(frames, ignore_index=True)

    if combined.empty:
        empty_df = pd.DataFrame(columns=["StockCode", "week_start", "units", "revenue"])
        return empty_df, {"complete_weeks": 0, "clipped_units_lost": 0.0, "clipped_revenue_lost": 0.0}

    first_complete, last_complete = _complete_week_bounds(combined["InvoiceDate"])
    if first_complete > last_complete:
        empty_df = pd.DataFrame(columns=["StockCode", "week_start", "units", "revenue"])
        return empty_df, {"complete_weeks": 0, "clipped_units_lost": 0.0, "clipped_revenue_lost": 0.0}

    combined["week_start"] = (
        combined["InvoiceDate"].dt.normalize()
        - pd.to_timedelta(combined["InvoiceDate"].dt.day_of_week, unit="D")
    )

    # First sale week per product comes from positive sales (not cancellations), clamped to first_complete.
    sales_weeks = (
        sales["InvoiceDate"].dt.normalize()
        - pd.to_timedelta(sales["InvoiceDate"].dt.day_of_week, unit="D")
    )
    first_sale_by_sku = (
        pd.DataFrame({"StockCode": sales["StockCode"], "week_start": sales_weeks})
        .groupby("StockCode", as_index=False)["week_start"]
        .min()
        .rename(columns={"week_start": "first_sale_week"})
    )
    first_sale_by_sku["start_week"] = first_sale_by_sku["first_sale_week"].clip(lower=first_complete)
    first_sale_by_sku = first_sale_by_sku[first_sale_by_sku["start_week"] <= last_complete]

    in_bounds = combined[
        (combined["week_start"] >= first_complete) & (combined["week_start"] <= last_complete)
    ]
    rows_dropped_incomplete_weeks = int(len(combined) - len(in_bounds))

    agg = (
        in_bounds.groupby(["StockCode", "week_start"], as_index=False)
        .agg(units=("Quantity", "sum"), revenue=("Revenue", "sum"))
    )

    neg_units_mask = agg["units"] < 0
    neg_rev_mask = agg["revenue"] < 0
    clipped_units_lost = float((-agg.loc[neg_units_mask, "units"]).sum())
    clipped_revenue_lost = float((-agg.loc[neg_rev_mask, "revenue"]).sum())
    clipped_unit_weeks = int(neg_units_mask.sum())
    clipped_rev_weeks = int(neg_rev_mask.sum())

    agg["units"] = agg["units"].clip(lower=0)
    agg["revenue"] = agg["revenue"].clip(lower=0.0)

    # Build (StockCode, week_start) grid from each product's first sale week up to last_complete.
    all_weeks = pd.date_range(first_complete, last_complete, freq="7D")
    grid_parts = [
        pd.DataFrame(
            {
                "StockCode": row.StockCode,
                "week_start": all_weeks[all_weeks >= row.start_week],
            }
        )
        for row in first_sale_by_sku.itertuples(index=False)
    ]
    if not grid_parts:
        empty_df = pd.DataFrame(columns=["StockCode", "week_start", "units", "revenue"])
        return empty_df, {"complete_weeks": int(len(all_weeks)), "clipped_units_lost": 0.0, "clipped_revenue_lost": 0.0}

    grid = pd.concat(grid_parts, ignore_index=True)

    weekly = grid.merge(agg, on=["StockCode", "week_start"], how="left")
    zero_filled_weeks = int(weekly["units"].isna().sum())
    weekly["units"] = weekly["units"].fillna(0).astype("int64")
    weekly["revenue"] = weekly["revenue"].fillna(0.0).astype("float64")
    weekly = weekly.sort_values(["StockCode", "week_start"]).reset_index(drop=True)

    log = {
        "first_complete_week": str(first_complete.date()),
        "last_complete_week": str(last_complete.date()),
        "complete_weeks": int(len(all_weeks)),
        "rows_dropped_incomplete_weeks": rows_dropped_incomplete_weeks,
        "products_in_weekly_table": int(first_sale_by_sku["StockCode"].nunique()),
        "weekly_rows": int(len(weekly)),
        "zero_filled_weeks": zero_filled_weeks,
        "clipped_unit_weeks": clipped_unit_weeks,
        "clipped_units_lost": clipped_units_lost,
        "clipped_revenue_weeks": clipped_rev_weeks,
        "clipped_revenue_lost": round(clipped_revenue_lost, 2),
    }
    return weekly, log


def save_to_sqlite(
    tables: dict[str, pd.DataFrame],
    db_path: Path | str = DEFAULT_SQLITE_PATH,
) -> Path:
    """Persist cleaned DataFrames to a SQLite database, replacing existing tables."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        for table_name, df in tables.items():
            df.to_sql(table_name, conn, if_exists="replace", index=False)
    finally:
        conn.close()
    return path


def _flatten_log_to_dataframe(log: dict[str, Any]) -> pd.DataFrame:
    """Convert scalar preprocessing metrics into a flat DataFrame for SQLite logging."""
    rows = [
        {"metric": key, "value": str(value)}
        for key, value in log.items()
        if not isinstance(value, (list, dict))
    ]
    return pd.DataFrame(rows)


def run_preprocessing_pipeline(
    excel_path: Path | str = DEFAULT_RAW_EXCEL_PATH,
    db_path: Path | str = DEFAULT_SQLITE_PATH,
    large_order_qty_threshold: int = 5000,
) -> dict[str, Any]:
    """Run the full preprocessing pipeline and save sales, cancellations, and weekly tables to SQLite."""
    sheets = load_raw_sheets(excel_path)
    merged, overlap_log = merge_sheets_remove_overlap(sheets)
    sales, cancellations, clean_log = clean_transactions(
        merged, large_order_qty_threshold=large_order_qty_threshold
    )
    weekly_sales, weekly_log = build_weekly_product_sales(sales, cancellations)

    full_log = {**overlap_log, **clean_log, **weekly_log}
    log_df = _flatten_log_to_dataframe(full_log)

    saved_path = save_to_sqlite(
        {
            "sales": sales,
            "cancellations": cancellations,
            "weekly_sales": weekly_sales,
            "cleaning_log": log_df,
        },
        db_path=db_path,
    )
    full_log["sqlite_path"] = str(saved_path)
    return full_log


if __name__ == "__main__":
    summary = run_preprocessing_pipeline()
    print(json.dumps(summary, indent=2, default=str))
