"""Demand forecast page view displaying actuals, forecasts, and 80% error ranges."""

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

from src.theme import ACTUAL_COLOR, FORECAST_COLOR, TEXT_COLOR, style_chart  # noqa: E402

PROCESSED_DIR = ROOT_DIR / "data" / "processed"


@st.cache_data
def load_forecast_data() -> dict[str, pd.DataFrame]:
    """Load lightweight forecast, actuals, and evaluation tables from data/processed."""
    return {
        "weekly_totals": pd.read_csv(PROCESSED_DIR / "weekly_totals.csv", parse_dates=["week_start"]),
        "top30_meta": pd.read_csv(PROCESSED_DIR / "top30_products.csv"),
        "top30_weekly": pd.read_csv(PROCESSED_DIR / "top30_weekly_units.csv", parse_dates=["week_start"]),
        "holdout_preds": pd.read_csv(PROCESSED_DIR / "holdout_predictions.csv", parse_dates=["week_start"]),
        "holdout_summary": pd.read_csv(PROCESSED_DIR / "holdout_test_summary.csv"),
        "backtest_summary": pd.read_csv(PROCESSED_DIR / "model_backtest_summary.csv"),
        "next_4": pd.read_csv(PROCESSED_DIR / "next_4week_forecasts.csv", parse_dates=["week_start"]),
    }


def render_forecast() -> None:
    """Render the Forecast page for total sales or any of the top 30 products."""
    st.title("Forecast")
    st.caption("Actual weekly history, 8-week holdout check, and next 4-week forecast with 80% backtest range")

    data = load_forecast_data()
    top30 = data["top30_meta"]
    sku_options = [f"{r.StockCode} - {r.Description}" for r in top30.itertuples(index=False)]
    options = ["Total Revenue (GBP)", "Total Units"] + sku_options

    ctrl_left, ctrl_right = st.columns([2, 1])
    selected = ctrl_left.selectbox("Select target series", options)
    window_choice = ctrl_right.radio("History window", ["Last 28 weeks", "All weeks"], horizontal=True)

    is_currency = selected == "Total Revenue (GBP)"
    if selected == "Total Revenue (GBP)":
        target_key = "weekly_total_revenue_gbp"
        summary_target = "weekly_total_revenue_gbp"
        sku_code = "ALL"
        hist_df = data["weekly_totals"][["week_start", "total_revenue_gbp"]].rename(
            columns={"total_revenue_gbp": "actual"}
        )
        ylabel = "Revenue (GBP)"
    elif selected == "Total Units":
        target_key = "weekly_total_units"
        summary_target = "weekly_total_units"
        sku_code = "ALL"
        hist_df = data["weekly_totals"][["week_start", "total_units"]].rename(
            columns={"total_units": "actual"}
        )
        ylabel = "Units"
    else:
        target_key = "top30_units"
        summary_target = "top30_units_pooled"
        sku_code = selected.split(" - ", 1)[0]
        hist_df = (
            data["top30_weekly"][data["top30_weekly"]["StockCode"] == sku_code][["week_start", "units"]]
            .rename(columns={"units": "actual"})
            .sort_values("week_start")
        )
        ylabel = "Units"

    ho_best = data["holdout_preds"][
        (data["holdout_preds"]["target"] == target_key)
        & (data["holdout_preds"]["StockCode"] == sku_code)
        & (data["holdout_preds"]["is_best_backtest"])
    ].sort_values("week_start")

    nxt_df = data["next_4"][
        (data["next_4"]["target"] == target_key) & (data["next_4"]["StockCode"] == sku_code)
    ].sort_values("week_start")

    best_model = str(nxt_df["model"].iloc[0])
    bt_row = data["backtest_summary"][
        (data["backtest_summary"]["target"] == summary_target)
        & (data["backtest_summary"]["model"] == best_model)
    ].iloc[0]
    ho_rows = data["holdout_summary"][data["holdout_summary"]["target"] == summary_target]
    ho_best_row = ho_rows[ho_rows["is_best_backtest"]].iloc[0]

    next4_total = float(nxt_df["predicted"].sum())
    next4_low = float(nxt_df["lower_80"].sum())
    next4_high = float(nxt_df["upper_80"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", best_model)
    c2.metric("Backtest WAPE", f"{bt_row['overall_wape'] * 100:.2f}%")
    c3.metric("Holdout WAPE (8w)", f"{ho_best_row['holdout_wape'] * 100:.2f}%")
    if is_currency:
        c4.metric("Next 4-Week Forecast", f"£{next4_total:,.0f}")
    else:
        c4.metric("Next 4-Week Forecast", f"{next4_total:,.0f} units")

    hist_plot = hist_df.tail(28) if window_choice == "Last 28 weeks" else hist_df
    forecast_band = pd.concat(
        [
            ho_best[["week_start", "predicted", "lower_80", "upper_80"]],
            nxt_df[["week_start", "predicted", "lower_80", "upper_80"]],
        ],
        ignore_index=True,
    ).sort_values("week_start")

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.plot(hist_plot["week_start"], hist_plot["actual"], color=ACTUAL_COLOR, linewidth=2.2, label="Actual")
    ax.plot(
        forecast_band["week_start"],
        forecast_band["predicted"],
        color=FORECAST_COLOR,
        linestyle="--",
        linewidth=2.2,
        label=f"Forecast ({best_model})",
    )
    ax.fill_between(
        forecast_band["week_start"],
        forecast_band["lower_80"],
        forecast_band["upper_80"],
        color=FORECAST_COLOR,
        alpha=0.20,
        label="80% backtest error range",
    )
    forecast_start = nxt_df["week_start"].min()
    ax.axvline(forecast_start, color=TEXT_COLOR, linestyle=":", linewidth=1.1, alpha=0.7)

    style_chart(ax, f"{selected}: Actual vs Forecast", "Week Starting (Monday)", ylabel)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%Y"))
    if is_currency:
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    else:
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("Next 4-Week Forecast")
        tbl = nxt_df[["week_start", "predicted", "lower_80", "upper_80"]].copy()
        tbl["week_start"] = tbl["week_start"].dt.strftime("%Y-%m-%d")
        st.dataframe(tbl, width="stretch", hide_index=True)
        unit_lbl = "£" if is_currency else "units "
        st.caption(
            f"4-week cumulative 80% range: {unit_lbl}{next4_low:,.0f} to {unit_lbl}{next4_high:,.0f}"
        )

    with right:
        st.subheader("Holdout Comparison vs Baselines")
        comp = ho_rows[["model", "is_best_backtest", "holdout_wape", "holdout_mae"]].copy()
        comp["holdout_wape"] = (comp["holdout_wape"] * 100).round(2)
        comp = comp.rename(
            columns={
                "model": "Model",
                "is_best_backtest": "Backtest Winner",
                "holdout_wape": "Holdout WAPE (%)",
                "holdout_mae": "Holdout MAE",
            }
        )
        st.dataframe(comp, width="stretch", hide_index=True)


render_forecast()
