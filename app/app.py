"""DemandLens Streamlit application entrypoint."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.theme import BACKGROUND_COLOR, CARD_COLOR, TEXT_COLOR  # noqa: E402

st.set_page_config(
    page_title="DemandLens",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {BACKGROUND_COLOR};
        color: {TEXT_COLOR};
        font-family: sans-serif;
    }}
    [data-testid="stMetric"] {{
        background-color: {CARD_COLOR};
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 14px 16px;
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {{
        color: {TEXT_COLOR};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("DemandLens")
    st.caption("Weekly sales forecasting and inventory reorder planner (GBP)")

pages = [
    st.Page("views/overview.py", title="Overview", default=True),
    st.Page("views/products.py", title="Products"),
    st.Page("views/customers.py", title="Customers"),
    st.Page("views/forecast.py", title="Forecast"),
    st.Page("views/reorder_planner.py", title="Reorder Planner"),
]

navigation = st.navigation(pages)
navigation.run()
