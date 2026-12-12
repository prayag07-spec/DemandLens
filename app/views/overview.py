"""Overview page view displaying net revenue, orders, units, and weekly trends."""

import json
from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.theme import ACTUAL_COLOR, FORECAST_COLOR, style_chart  # noqa: E402

PROCESSED_DIR = ROOT_DIR / "data" / "processed"


@st.cache_data
def load_overview_data() -> tuple[dict, pd.DataFrame]:
    """Load precomputed overview KPIs and weekly totals from data/processed."""
    kpis = json.loads((PROCESSED_DIR / "overview_kpis.json").read_text(encoding="utf-8"))
    weekly = pd.read_csv(PROCESSED_DIR / "weekly_totals.csv")
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    return kpis, weekly


def _plot_weekly_series(
    dates: pd.Series,
    values: pd.Series,
    title: str,
    ylabel: str,
    color: str,
    currency: bool = False,
) -> plt.Figure:
    """Create a styled weekly trend line chart."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(dates, values, color=color, linewidth=2.0)
    style_chart(ax, title=title, xlabel="Week Starting (Monday)", ylabel=ylabel)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    if currency:
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    else:
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    return fig


def render_overview() -> None:
    """Render the Overview page with KPI cards above weekly trend charts."""
    st.title("Overview")
    kpis, weekly = load_overview_data()
    st.caption(
        f"Complete Monday-Sunday weeks: {kpis['first_complete_week']} to "
        f"{kpis['last_complete_week']} ({kpis['complete_weeks']} weeks, "
        f"{kpis['active_products']:,} products)"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Net Revenue (GBP)", f"£{kpis['net_revenue_gbp']:,.0f}")
    col2.metric("Total Orders", f"{kpis['total_orders']:,}")
    col3.metric("Net Units Sold", f"{kpis['net_units']:,}")
    col4.metric("Avg Weekly Revenue", f"£{weekly['total_revenue_gbp'].mean():,.0f}")

    rev_fig = _plot_weekly_series(
        weekly["week_start"],
        weekly["total_revenue_gbp"],
        title="Weekly Net Revenue (GBP)",
        ylabel="Revenue (GBP)",
        color=ACTUAL_COLOR,
        currency=True,
    )
    st.pyplot(rev_fig, width="stretch")
    plt.close(rev_fig)

    left_col, right_col = st.columns(2)
    with left_col:
        units_fig = _plot_weekly_series(
            weekly["week_start"],
            weekly["total_units"],
            title="Weekly Net Units Sold",
            ylabel="Units",
            color=ACTUAL_COLOR,
        )
        st.pyplot(units_fig, width="stretch")
        plt.close(units_fig)

    with right_col:
        orders_fig = _plot_weekly_series(
            weekly["week_start"],
            weekly["orders"],
            title="Weekly Orders",
            ylabel="Orders",
            color=FORECAST_COLOR,
        )
        st.pyplot(orders_fig, width="stretch")
        plt.close(orders_fig)


render_overview()
