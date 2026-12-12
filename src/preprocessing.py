"""Data loading and cleaning utilities for UCI Online Retail II."""

from pathlib import Path
import pandas as pd

DEFAULT_RAW_EXCEL_PATH = Path("data/raw/online_retail_II.xlsx")


def load_raw_sheets(excel_path: Path | str = DEFAULT_RAW_EXCEL_PATH) -> dict[str, pd.DataFrame]:
    """Load all sheets from the raw UCI Online Retail II Excel workbook."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    return pd.read_excel(path, sheet_name=None, engine="openpyxl")
