"""Customers RFM segmentation page view."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.theme import ACTUAL_COLOR, FORECAST_COLOR, WARNING_COLOR, style_chart  # noqa: E402

PROCESSED_DIR = ROOT_DIR / "data" / "processed"


@st.cache_data
def load_rfm_summary() -> pd.DataFrame:
    """Load precomputed RFM segment summary table."""
    return pd.read_csv(PROCESSED_DIR / "rfm_segment_summary.csv")


def render_customers() -> None:
    """Render the Customers RFM segmentation page."""
    st.title("Customers")
    st.caption(
        "RFM scores (1-5) computed on identified customers only; rows missing Customer ID are excluded."
    )

    rfm = load_rfm_summary()
    total_cust = int(rfm["customers"].sum())
    champ = rfm[rfm["segment"] == "Champions"].iloc[0]
    at_risk = rfm[rfm["segment"] == "At Risk"].iloc[0]
    loyal = rfm[rfm["segment"] == "Loyal"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Identified Customers", f"{total_cust:,}")
    c2.metric("Champions", f"{int(champ['customers']):,} ({champ['customer_pct']:.1f}%)")
    c3.metric("Champions Revenue Share", f"{champ['revenue_pct']:.1f}%")
    c4.metric("At Risk Revenue (GBP)", f"£{at_risk['total_revenue_gbp']:,.0f}")

    left, right = st.columns(2)
    with left:
        fig_cnt, ax1 = plt.subplots(figsize=(6.4, 4.0))
        colors = [WARNING_COLOR if s == "At Risk" else ACTUAL_COLOR for s in rfm["segment"]]
        ax1.bar(rfm["segment"], rfm["customers"], color=colors, width=0.6)
        style_chart(ax1, "Customer Count by RFM Segment", "Segment", "Customers")
        ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        ax1.tick_params(axis="x", rotation=20)
        fig_cnt.tight_layout()
        st.pyplot(fig_cnt, width="stretch")
        plt.close(fig_cnt)

    with right:
        fig_rev, ax2 = plt.subplots(figsize=(6.4, 4.0))
        ax2.bar(rfm["segment"], rfm["revenue_pct"], color=FORECAST_COLOR, width=0.6)
        style_chart(ax2, "Revenue Share (%) by RFM Segment", "Segment", "Revenue Share (%)")
        ax2.tick_params(axis="x", rotation=20)
        fig_rev.tight_layout()
        st.pyplot(fig_rev, width="stretch")
        plt.close(fig_rev)

    st.subheader("Segment Metrics and Recommended Actions")
    display_df = rfm.rename(
        columns={
            "segment": "Segment",
            "customers": "Customers",
            "customer_pct": "Customers (%)",
            "total_revenue_gbp": "Revenue (GBP)",
            "revenue_pct": "Revenue (%)",
            "avg_recency_days": "Avg Recency (Days)",
            "avg_frequency": "Avg Orders",
            "avg_monetary_gbp": "Avg Spend (GBP)",
            "recommended_action": "Recommended Action",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)
    st.caption(
        f"Combined Champions + Loyal account for {champ['customer_pct'] + loyal['customer_pct']:.1f}% "
        f"of identified customers and {champ['revenue_pct'] + loyal['revenue_pct']:.1f}% of identified revenue."
    )


render_customers()
