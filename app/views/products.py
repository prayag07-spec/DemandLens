"""Products page view showing best/worst sellers and 8-week demand movers."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.theme import ACTUAL_COLOR, WARNING_COLOR, style_chart  # noqa: E402

PROCESSED_DIR = ROOT_DIR / "data" / "processed"


@st.cache_data
def load_product_performance() -> pd.DataFrame:
    """Load precomputed product performance and 8-week change metrics."""
    return pd.read_csv(PROCESSED_DIR / "product_performance.csv")


def _short_label(row: pd.Series, max_len: int = 24) -> str:
    """Format a compact StockCode - Description label for bar charts."""
    desc = str(row["Description"])[:max_len]
    return f"{row['StockCode']} - {desc}"


def _plot_horizontal_bars(
    labels: list[str],
    values: pd.Series,
    title: str,
    xlabel: str,
    color: str,
    currency: bool = False,
) -> plt.Figure:
    """Render a styled horizontal bar chart with top-most bar on top."""
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.barh(labels[::-1], list(values)[::-1], color=color)
    style_chart(ax, title=title, xlabel=xlabel, ylabel="", horizontal_grid=False)
    ax.xaxis.grid(True, linestyle="-", linewidth=0.6, color="#E5E7EB")
    ax.set_axisbelow(True)
    if currency:
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    else:
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    return fig


def render_products() -> None:
    """Render the Products view with best/worst sellers and 8-week rising/falling movers."""
    st.title("Products")
    st.caption("Complete-week net sales across all active products (GBP) and 8-week momentum")

    perf = load_product_performance()
    active = perf[perf["total_revenue_gbp"] > 0].copy()

    top_rev = active.nlargest(15, "total_revenue_gbp")
    worst_rev = active.nsmallest(15, "total_revenue_gbp")
    rising = perf[perf["unit_change_8w"] > 0].nlargest(15, "unit_change_8w")
    falling = perf[perf["unit_change_8w"] < 0].nsmallest(15, "unit_change_8w")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Products", f"{len(active):,}")
    c2.metric("Top Seller Revenue", f"£{top_rev.iloc[0]['total_revenue_gbp']:,.0f}")
    c3.metric("Top Rising (8w)", f"+{int(rising.iloc[0]['unit_change_8w']):,} units")
    c4.metric("Top Falling (8w)", f"{int(falling.iloc[0]['unit_change_8w']):,} units")

    tab_rank, tab_movers = st.tabs(["Best & Worst Sellers", "Last 8 Weeks vs Previous 8 Weeks"])

    with tab_rank:
        left, right = st.columns(2)
        with left:
            top10 = top_rev.head(10)
            fig_best = _plot_horizontal_bars(
                [_short_label(r) for _, r in top10.iterrows()],
                top10["total_revenue_gbp"],
                title="Top 10 Products by Net Revenue (GBP)",
                xlabel="Net Revenue (GBP)",
                color=ACTUAL_COLOR,
                currency=True,
            )
            st.pyplot(fig_best, width="stretch")
            plt.close(fig_best)

        with right:
            bot10 = worst_rev.head(10)
            fig_worst = _plot_horizontal_bars(
                [_short_label(r) for _, r in bot10.iterrows()],
                bot10["total_revenue_gbp"],
                title="Bottom 10 Active Products by Net Revenue (GBP)",
                xlabel="Net Revenue (GBP)",
                color=WARNING_COLOR,
                currency=True,
            )
            st.pyplot(fig_worst, width="stretch")
            plt.close(fig_worst)

        t_left, t_right = st.columns(2)
        with t_left:
            st.subheader("Top 15 Sellers")
            st.dataframe(
                top_rev[["StockCode", "Description", "total_units", "total_revenue_gbp"]],
                width="stretch",
                hide_index=True,
            )
        with t_right:
            st.subheader("Bottom 15 Active Sellers")
            st.dataframe(
                worst_rev[["StockCode", "Description", "total_units", "total_revenue_gbp"]],
                width="stretch",
                hide_index=True,
            )

    with tab_movers:
        left, right = st.columns(2)
        with left:
            rise10 = rising.head(10)
            fig_rise = _plot_horizontal_bars(
                [_short_label(r) for _, r in rise10.iterrows()],
                rise10["unit_change_8w"],
                title="Top 10 Rising Demand (Last 8w - Prev 8w)",
                xlabel="Unit Change",
                color=ACTUAL_COLOR,
            )
            st.pyplot(fig_rise, width="stretch")
            plt.close(fig_rise)

        with right:
            fall10 = falling.head(10)
            fig_fall = _plot_horizontal_bars(
                [_short_label(r) for _, r in fall10.iterrows()],
                fall10["unit_change_8w"],
                title="Top 10 Falling Demand (Last 8w - Prev 8w)",
                xlabel="Unit Change",
                color=WARNING_COLOR,
            )
            st.pyplot(fig_fall, width="stretch")
            plt.close(fig_fall)

        m_left, m_right = st.columns(2)
        cols = ["StockCode", "Description", "prev_8w_units", "last_8w_units", "unit_change_8w"]
        with m_left:
            st.subheader("Top 15 Rising Products")
            st.dataframe(rising[cols], width="stretch", hide_index=True)
        with m_right:
            st.subheader("Top 15 Falling Products")
            st.dataframe(falling[cols], width="stretch", hide_index=True)


render_products()
