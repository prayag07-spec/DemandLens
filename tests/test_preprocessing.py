import pandas as pd
import pytest

from src.preprocessing import load_raw_sheets


def test_load_raw_sheets_reads_multiple_sheets(tmp_path):
    xlsx_path = tmp_path / "sample.xlsx"
    df1 = pd.DataFrame({"Invoice": ["489434"], "Quantity": [12], "Price": [6.95]})
    df2 = pd.DataFrame({"Invoice": ["536365"], "Quantity": [6], "Price": [2.55]})

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df1.to_excel(writer, sheet_name="Year 2009-2010", index=False)
        df2.to_excel(writer, sheet_name="Year 2010-2011", index=False)

    sheets = load_raw_sheets(xlsx_path)
    assert list(sheets.keys()) == ["Year 2009-2010", "Year 2010-2011"]
    assert sheets["Year 2009-2010"].shape == (1, 3)
    assert sheets["Year 2010-2011"].shape == (1, 3)


def test_load_raw_sheets_raises_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_sheets(tmp_path / "missing.xlsx")
