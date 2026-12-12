"""Reorder planner page view for stock-adjusted 4-week reorder quantities."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.reorder import compute_reorder_quantity  # noqa: E402
from src.theme import WARNING_COLOR  # noqa: E402

PROCESSED_DIR = ROOT_DIR / "data" / "processed"


@st.cache_data
def load_reorder_table() -> pd.DataFrame:
    """Load precomputed 4-week product forecasts and 90th-percentile shortfalls."""
    return pd.read_csv(PROCESSED_DIR / "reorder_table.csv")


def render_reorder_planner() -> None:
    """Render the Reorder Planner view with interactive stock inputs."""
    st.title("Reorder Planner")
    st.caption(
        "Reorder = max(0, 4-week forecast + 90th percentile of 4-week backtest shortfall - current stock)"
    )

    df = load_reorder_table()
    labels = [f"{r.StockCode} - {r.Description}" for r in df.itertuples(index=False)]

    sel_col, stock_col = st.columns([2, 1])
    selected = sel_col.selectbox("Select product", labels)
    current_stock = stock_col.number_input("Current stock (units)", min_value=0, value=0, step=50)

    sel_code = selected.split(" - ", 1)[0]
    row = df[df["StockCode"] == sel_code].iloc[0]

    forecast_4w = float(row["forecast_4w_units"])
    shortfall_p90 = float(row["shortfall_p90"])
    reorder_qty = compute_reorder_quantity(forecast_4w, shortfall_p90, float(current_stock))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("4-Week Forecast", f"{forecast_4w:,.0f} units")
    c2.metric("90th-Pct Shortfall Buffer", f"{shortfall_p90:,.0f} units")
    c3.metric("Current Stock", f"{current_stock:,} units")
    c4.metric("Suggested Reorder", f"{reorder_qty:,.0f} units")

    if current_stock < forecast_4w:
        st.markdown(
            f"<p style='color:{WARNING_COLOR}; font-weight:600;'>"
            f"Stock alert: current stock ({current_stock:,}) is below the 4-week base forecast ({forecast_4w:,.0f})."
            "</p>",
            unsafe_allow_html=True,
        )

    st.subheader("Batch Reorder Planner (Top 30 Products)")
    st.caption("Edit the Current Stock column below to calculate reorder quantities across all 30 products.")

    edit_df = df[
        ["StockCode", "Description", "model_used", "forecast_4w_units", "shortfall_p90"]
    ].copy()
    edit_df["current_stock"] = 0
    edit_df.loc[edit_df["StockCode"] == sel_code, "current_stock"] = int(current_stock)

    edited = st.data_editor(
        edit_df,
        disabled=["StockCode", "Description", "model_used", "forecast_4w_units", "shortfall_p90"],
        width="stretch",
        hide_index=True,
    )
    edited["suggested_reorder"] = [
        round(compute_reorder_quantity(r.forecast_4w_units, r.shortfall_p90, max(0.0, float(r.current_stock))), 0)
        for r in edited.itertuples(index=False)
    ]

    total_reorder = int(edited["suggested_reorder"].sum())
    st.metric("Total Suggested Reorder Across All 30 SKUs", f"{total_reorder:,} units")
    st.dataframe(
        edited[["StockCode", "Description", "forecast_4w_units", "shortfall_p90", "current_stock", "suggested_reorder"]],
        width="stretch",
        hide_index=True,
    )


render_reorder_planner()
