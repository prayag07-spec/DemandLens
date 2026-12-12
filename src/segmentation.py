"""Customer RFM scoring, segmentation, and lightweight app summary exports."""

import json
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

SEGMENT_ORDER: list[str] = [
    "Champions",
    "Loyal",
    "New",
    "At Risk",
    "Lost",
    "Needs Attention",
]

SEGMENT_ACTIONS: dict[str, str] = {
    "Champions": "Reward with early access to seasonal launches and VIP volume pricing.",
    "Loyal": "Cross-sell complementary top SKUs and offer repeat-order bundles.",
    "New": "Send a welcome follow-up and second-order incentive within 30 days.",
    "At Risk": "Launch a targeted win-back offer featuring their past top-ordered items.",
    "Lost": "Test a low-cost seasonal reactivation email before suppressing outreach.",
    "Needs Attention": "Send timely restock reminders to convert occasional buyers into regulars.",
}


def assign_rfm_segment(r_score: int, f_score: int) -> str:
    """Assign an RFM segment in the required priority order."""
    if r_score >= 4 and f_score >= 4:
        return "Champions"
    if r_score >= 3 and f_score >= 3:
        return "Loyal"
    if r_score >= 4 and f_score <= 2:
        return "New"
    if r_score <= 2 and f_score >= 3:
        return "At Risk"
    if r_score <= 2 and f_score <= 2:
        return "Lost"
    return "Needs Attention"


def _quintile_score(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Score a numeric Series from 1 to 5 using rank-based quintiles."""
    n_unique = len(series)
    if n_unique == 0:
        return pd.Series(dtype="int64")
    if n_unique < 5:
        ranks = series.rank(method="dense", ascending=ascending)
        scaled = ((ranks - 1) / max(1, ranks.max() - 1) * 4 + 1).round().astype("int64")
        return scaled.clip(1, 5)

    labels = [1, 2, 3, 4, 5] if ascending else [5, 4, 3, 2, 1]
    return pd.qcut(series.rank(method="first"), q=5, labels=labels).astype("int64")


def compute_rfm_scores(
    sales_df: pd.DataFrame,
    snapshot_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary values, 1-5 scores, and segments for identified customers."""
    identified = sales_df[sales_df["Customer ID"].notna()].copy()
    if identified.empty:
        raise ValueError("No rows with non-null Customer ID found for RFM scoring")

    identified["InvoiceDate"] = pd.to_datetime(identified["InvoiceDate"])
    ref_date = (
        pd.Timestamp(snapshot_date)
        if snapshot_date is not None
        else identified["InvoiceDate"].max() + pd.Timedelta(days=1)
    )

    rfm = (
        identified.groupby("Customer ID", as_index=False)
        .agg(
            last_purchase=("InvoiceDate", "max"),
            frequency=("Invoice", "nunique"),
            monetary_gbp=("Revenue", "sum"),
        )
    )
    rfm["recency_days"] = (ref_date - rfm["last_purchase"]).dt.days.astype("int64")
    rfm["R_score"] = _quintile_score(rfm["recency_days"], ascending=False)
    rfm["F_score"] = _quintile_score(rfm["frequency"], ascending=True)
    rfm["M_score"] = _quintile_score(rfm["monetary_gbp"], ascending=True)
    rfm["segment"] = [
        assign_rfm_segment(int(r), int(f)) for r, f in zip(rfm["R_score"], rfm["F_score"])
    ]
    rfm["recommended_action"] = rfm["segment"].map(SEGMENT_ACTIONS)
    return rfm


def summarize_rfm_segments(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customer counts, GBP revenue, and averages per RFM segment."""
    summary = (
        rfm_df.groupby("segment", as_index=False)
        .agg(
            customers=("Customer ID", "count"),
            total_revenue_gbp=("monetary_gbp", "sum"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary_gbp=("monetary_gbp", "mean"),
        )
    )
    total_customers = max(1, int(summary["customers"].sum()))
    total_revenue = max(1e-9, float(summary["total_revenue_gbp"].sum()))

    summary["customer_pct"] = (100.0 * summary["customers"] / total_customers).round(2)
    summary["revenue_pct"] = (100.0 * summary["total_revenue_gbp"] / total_revenue).round(2)
    summary["total_revenue_gbp"] = summary["total_revenue_gbp"].round(2)
    summary["avg_recency_days"] = summary["avg_recency_days"].round(1)
    summary["avg_frequency"] = summary["avg_frequency"].round(1)
    summary["avg_monetary_gbp"] = summary["avg_monetary_gbp"].round(2)
    summary["recommended_action"] = summary["segment"].map(SEGMENT_ACTIONS)

    order_map = {name: idx for idx, name in enumerate(SEGMENT_ORDER)}
    summary["_order"] = summary["segment"].map(order_map).fillna(99)
    summary = summary.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return summary[
        [
            "segment",
            "customers",
            "customer_pct",
            "total_revenue_gbp",
            "revenue_pct",
            "avg_recency_days",
            "avg_frequency",
            "avg_monetary_gbp",
            "recommended_action",
        ]
    ]


def build_product_performance(
    weekly_df: pd.DataFrame,
    descriptions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize total performance and last-8-weeks vs previous-8-weeks unit change per StockCode."""
    work = weekly_df.copy()
    work["week_start"] = pd.to_datetime(work["week_start"])
    all_weeks = sorted(work["week_start"].unique())
    if len(all_weeks) < 16:
        raise ValueError("Need at least 16 complete weeks to compare last 8 vs previous 8 weeks")

    last_8 = set(all_weeks[-8:])
    prev_8 = set(all_weeks[-16:-8])

    totals = work.groupby("StockCode", as_index=False).agg(
        total_units=("units", "sum"),
        total_revenue_gbp=("revenue", "sum"),
        tracked_weeks=("week_start", "count"),
    )
    last_8_df = (
        work[work["week_start"].isin(last_8)]
        .groupby("StockCode", as_index=False)["units"]
        .sum()
        .rename(columns={"units": "last_8w_units"})
    )
    prev_8_df = (
        work[work["week_start"].isin(prev_8)]
        .groupby("StockCode", as_index=False)["units"]
        .sum()
        .rename(columns={"units": "prev_8w_units"})
    )

    perf = (
        totals.merge(descriptions_df, on="StockCode", how="left")
        .merge(last_8_df, on="StockCode", how="left")
        .merge(prev_8_df, on="StockCode", how="left")
    )
    perf["Description"] = perf["Description"].fillna("Unknown")
    perf["last_8w_units"] = perf["last_8w_units"].fillna(0).astype("int64")
    perf["prev_8w_units"] = perf["prev_8w_units"].fillna(0).astype("int64")
    perf["unit_change_8w"] = perf["last_8w_units"] - perf["prev_8w_units"]
    perf["total_revenue_gbp"] = perf["total_revenue_gbp"].round(2)
    return perf.sort_values("total_revenue_gbp", ascending=False).reset_index(drop=True)


def export_rfm_and_product_summaries(
    db_path: Path | str = Path("data/processed/demandlens.db"),
    out_dir: Path | str = Path("data/processed"),
) -> dict[str, Any]:
    """Export small RFM segment and product performance CSVs for the Streamlit views."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        sales_rfm = pd.read_sql(
            'SELECT "Customer ID", Invoice, InvoiceDate, Revenue FROM sales WHERE "Customer ID" IS NOT NULL',
            conn,
        )
        weekly = pd.read_sql("SELECT StockCode, week_start, units, revenue FROM weekly_sales", conn)
        descriptions = pd.read_sql(
            "SELECT StockCode, MAX(Description) AS Description FROM sales WHERE Description IS NOT NULL GROUP BY StockCode",
            conn,
        )
    finally:
        conn.close()

    rfm_df = compute_rfm_scores(sales_rfm)
    segment_summary = summarize_rfm_segments(rfm_df)
    product_perf = build_product_performance(weekly, descriptions)

    segment_summary.to_csv(out / "rfm_segment_summary.csv", index=False)
    product_perf.to_csv(out / "product_performance.csv", index=False)

    return {
        "identified_customers": int(len(rfm_df)),
        "segments": segment_summary[["segment", "customers", "customer_pct", "revenue_pct"]].to_dict(orient="records"),
        "product_performance_rows": int(len(product_perf)),
    }


if __name__ == "__main__":
    print(json.dumps(export_rfm_and_product_summaries(), indent=2))
