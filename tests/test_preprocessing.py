import sqlite3

import pandas as pd
import pytest

from src.preprocessing import (
    build_weekly_product_sales,
    clean_transactions,
    load_raw_sheets,
    merge_sheets_remove_overlap,
    run_preprocessing_pipeline,
)
from src.segmentation import assign_rfm_segment, build_product_performance, compute_rfm_scores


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


def test_merge_sheets_remove_overlap_deduplicates_identical_window():
    df1 = pd.DataFrame(
        {
            "Invoice": ["100", "200"],
            "StockCode": ["85123A", "85123A"],
            "Quantity": [5, 3],
            "Price": [2.0, 2.0],
            "InvoiceDate": pd.to_datetime(["2010-11-30 10:00", "2010-12-01 09:00"]),
        }
    )
    df2 = pd.DataFrame(
        {
            "Invoice": ["200", "300"],
            "StockCode": ["85123A", "85123A"],
            "Quantity": [3, 4],
            "Price": [2.0, 2.0],
            "InvoiceDate": pd.to_datetime(["2010-12-01 09:00", "2010-12-10 11:00"]),
        }
    )

    merged, log = merge_sheets_remove_overlap({"s1": df1, "s2": df2})
    assert len(merged) == 3
    assert log["overlap_rows_removed"] == 1
    assert log["overlap_identical"] is True
    assert list(merged["Invoice"]) == ["100", "200", "300"]


def test_clean_transactions_filters_and_logs_correctly():
    df = pd.DataFrame(
        {
            "Invoice": ["101", "102", "103", "104", "105", "C106", "107", "108", "109"],
            "StockCode": [
                " 85123a ",
                " m ",
                "gift_0001_20",
                "pads",
                "sp1002",
                "85123A",
                "DCGS0058",
                "22111",
                "22112",
            ],
            "Description": ["Heart", "Manual", "Voucher", "Pads", "Chalkboard", "Heart", "Gum", "Bad price", "Writeoff"],
            "Quantity": [10, 1, 1, 2, 1, -4, 6000, 5, -10],
            "Price": [2.5, 10.0, 20.0, 5.0, 3.0, 2.5, 1.0, 0.0, 2.0],
            "InvoiceDate": pd.to_datetime(["2010-01-04"] * 9),
            "Customer ID": [12345.0, 12345.0, 12345.0, None, 12346.0, 12345.0, None, 12347.0, None],
            "Country": ["United Kingdom"] * 9,
        }
    )

    sales, cancellations, log = clean_transactions(df, large_order_qty_threshold=5000)

    assert set(sales["StockCode"]) == {"85123A", "PADS", "SP1002", "DCGS0058"}
    assert len(sales) == 4
    assert len(cancellations) == 1
    assert cancellations.iloc[0]["Invoice"] == "C106"
    assert log["removed_non_product"] == 2
    assert log["removed_non_positive_price"] == 1
    assert log["removed_non_cancel_non_positive_qty"] == 1
    assert log["sales_missing_customer_id"] == 2
    assert log["large_order_count"] == 1


def test_build_weekly_product_sales_complete_weeks_zero_fill_and_clip():
    # Week boundaries:
    # 2009-12-01 (Tue) -> dropped (incomplete start)
    # Complete weeks: 2009-12-07 (Mon), 2009-12-14 (Mon), 2009-12-21 (Mon)
    # 2009-12-29 (Tue) -> dropped (incomplete end)
    sales = pd.DataFrame(
        {
            "StockCode": ["SKU1", "SKU1", "SKU1", "SKU2", "SKU1"],
            "Quantity": [5, 10, 2, 4, 8],
            "Revenue": [10.0, 20.0, 4.0, 12.0, 16.0],
            "InvoiceDate": pd.to_datetime(
                ["2009-12-01", "2009-12-08", "2009-12-15", "2009-12-16", "2009-12-29"]
            ),
        }
    )
    cancellations = pd.DataFrame(
        {
            "StockCode": ["SKU1"],
            "Quantity": [-5],
            "Revenue": [-10.0],
            "InvoiceDate": pd.to_datetime(["2009-12-17"]),
        }
    )

    weekly, log = build_weekly_product_sales(sales, cancellations)

    assert log["first_complete_week"] == "2009-12-07"
    assert log["last_complete_week"] == "2009-12-21"
    assert log["complete_weeks"] == 3
    # SKU1 starts 2009-12-07 (3 weeks); SKU2 starts 2009-12-14 (2 weeks, NOT 2009-12-07!)
    sku1 = weekly[weekly["StockCode"] == "SKU1"].reset_index(drop=True)
    sku2 = weekly[weekly["StockCode"] == "SKU2"].reset_index(drop=True)

    assert list(sku1["week_start"].dt.strftime("%Y-%m-%d")) == ["2009-12-07", "2009-12-14", "2009-12-21"]
    assert list(sku1["units"]) == [10, 0, 0]
    assert list(sku1["revenue"]) == [20.0, 0.0, 0.0]
    assert list(sku2["week_start"].dt.strftime("%Y-%m-%d")) == ["2009-12-14", "2009-12-21"]
    assert list(sku2["units"]) == [4, 0]

    assert log["clipped_unit_weeks"] == 1
    assert log["clipped_units_lost"] == 3.0
    assert log["clipped_revenue_weeks"] == 1
    assert log["clipped_revenue_lost"] == 6.0


def test_run_preprocessing_pipeline_writes_sqlite(tmp_path):
    xlsx_path = tmp_path / "retail.xlsx"
    db_path = tmp_path / "demandlens.db"

    df1 = pd.DataFrame(
        {
            "Invoice": ["100", "101"],
            "StockCode": ["85123a", "POST"],
            "Description": ["Heart", "Postage"],
            "Quantity": [4, 1],
            "InvoiceDate": pd.to_datetime(["2010-11-08 10:00", "2010-11-09 10:00"]),
            "Price": [2.5, 15.0],
            "Customer ID": [1001.0, 1001.0],
            "Country": ["United Kingdom", "United Kingdom"],
        }
    )
    df2 = pd.DataFrame(
        {
            "Invoice": ["102"],
            "StockCode": ["85123A"],
            "Description": ["Heart"],
            "Quantity": [6],
            "InvoiceDate": pd.to_datetime(["2010-11-21 12:00"]),  # Sunday -> week 2010-11-15 complete
            "Price": [2.5],
            "Customer ID": [None],
            "Country": ["United Kingdom"],
        }
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df1.to_excel(writer, sheet_name="Year 2009-2010", index=False)
        df2.to_excel(writer, sheet_name="Year 2010-2011", index=False)

    log = run_preprocessing_pipeline(excel_path=xlsx_path, db_path=db_path)
    assert db_path.exists()
    assert log["sales_rows"] == 2
    assert log["removed_non_product"] == 1

    conn = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert tables == {"sales", "cancellations", "weekly_sales", "cleaning_log"}
        weekly = pd.read_sql("SELECT * FROM weekly_sales", conn)
        assert len(weekly) == 2
        assert list(weekly["units"]) == [4, 6]
    finally:
        conn.close()


def test_assign_rfm_segment_exact_priority_order():
    assert assign_rfm_segment(5, 5) == "Champions"
    assert assign_rfm_segment(4, 4) == "Champions"
    assert assign_rfm_segment(3, 4) == "Loyal"
    assert assign_rfm_segment(4, 3) == "Loyal"
    assert assign_rfm_segment(4, 2) == "New"
    assert assign_rfm_segment(5, 1) == "New"
    assert assign_rfm_segment(2, 3) == "At Risk"
    assert assign_rfm_segment(1, 5) == "At Risk"
    assert assign_rfm_segment(2, 2) == "Lost"
    assert assign_rfm_segment(1, 1) == "Lost"
    assert assign_rfm_segment(3, 2) == "Needs Attention"
    assert assign_rfm_segment(3, 1) == "Needs Attention"


def test_compute_rfm_scores_excludes_missing_customers():
    sales = pd.DataFrame(
        {
            "Customer ID": [1, 1, 2, 3, 4, 5, None],
            "Invoice": ["A1", "A2", "B1", "C1", "D1", "E1", "G1"],
            "InvoiceDate": pd.to_datetime(
                [
                    "2020-01-10",
                    "2020-01-15",
                    "2020-01-14",
                    "2020-01-08",
                    "2020-01-04",
                    "2020-01-01",
                    "2020-01-15",
                ]
            ),
            "Revenue": [100.0, 200.0, 50.0, 40.0, 30.0, 10.0, 999.0],
        }
    )
    rfm = compute_rfm_scores(sales, snapshot_date=pd.Timestamp("2020-01-16"))
    assert len(rfm) == 5
    assert set(rfm["R_score"]).issubset({1, 2, 3, 4, 5})
    assert set(rfm["F_score"]).issubset({1, 2, 3, 4, 5})
    assert set(rfm["M_score"]).issubset({1, 2, 3, 4, 5})
    cust1 = rfm[rfm["Customer ID"] == 1].iloc[0]
    assert cust1["R_score"] == 5
    assert cust1["F_score"] == 5
    assert cust1["segment"] == "Champions"


def test_build_product_performance_8w_comparison():
    weeks = pd.date_range("2020-01-06", periods=16, freq="7D")
    rows = []
    for idx, wk in enumerate(weeks):
        units = 10 if idx < 8 else 25
        rows.append({"StockCode": "SKU1", "week_start": wk, "units": units, "revenue": units * 2.0})
    perf = build_product_performance(
        pd.DataFrame(rows),
        pd.DataFrame({"StockCode": ["SKU1"], "Description": ["Test Item"]}),
    )
    assert perf.iloc[0]["prev_8w_units"] == 80
    assert perf.iloc[0]["last_8w_units"] == 200
    assert perf.iloc[0]["unit_change_8w"] == 120
