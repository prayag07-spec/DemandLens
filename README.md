# DemandLens

DemandLens is a weekly sales forecasting and inventory reorder web app for a UK online retailer. It turns two years of order history into 4-week demand forecasts with 80% uncertainty ranges, stock-adjusted reorder quantities for top products, and customer RFM segments with clear next actions.

## Live Demo

- **Live App:** https://demandlens-vaft2goh6c82eectzvbrxe.streamlit.app/

## Screenshots

### Overview
![DemandLens Overview](docs/screenshots/overview.png)

### Products
![DemandLens Products](docs/screenshots/products.png)

### Customers
![DemandLens Customers](docs/screenshots/customers.png)

### Forecast
![DemandLens Forecast](docs/screenshots/forecast.png)

### Reorder Planner
![DemandLens Reorder Planner](docs/screenshots/reorder_planner.png)

## Problem

Online retailers need to know how much stock to order before demand spikes—without over-ordering slow movers or running out of fast sellers. Raw transaction exports contain duplicate sheet overlaps, cancellations, postage fees, and missing customer IDs, so simple spreadsheets quickly break down. DemandLens cleans those transactions, checks whether machine learning actually beats simple baselines on unseen future weeks, and converts forecast uncertainty into practical reorder numbers.

## Dataset Credit

- **Source:** [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (Daqing Chen, 2019).
- **Coverage:** 1,067,371 transaction rows across two Excel sheets (`Year 2009-2010` and `Year 2010-2011`) from December 2009 to December 2011.
- **Currency:** British Pounds (`GBP` / `£`).

## Method

1. **Cleaning and Weekly Aggregation (`src/preprocessing.py`):**
   - Merged both sheets and removed 22,523 exact duplicate rows from the `2010-12-01` to `2010-12-09` date overlap.
   - Normalized `StockCode`, removed 5,813 non-product rows (postage, fees, manual adjustments, test items, gift vouchers) and 5,973 rows with `Price <= 0`, and separated 17,974 cancellations (`Invoice` starting with `C`) to net against sales.
   - Kept 226,882 sales rows without a `Customer ID` for demand forecasting, and kept 38 large-quantity rows (`|Quantity| >= 5,000`) while logging them.
   - Built a Monday–Sunday complete-week table across 104 weeks (`2009-12-07` to `2011-11-28`), zero-filling missing weeks only from each product's first sale week and clipping negative weekly totals at `0`.
2. **Features and Models (`src/features.py`, `src/models.py`):**
   - Engineered strictly past-only features (`lag_1`, `lag_2`, `lag_4`, shifted 4-week rolling mean and standard deviation, `week_of_year`, `month`).
   - Forecasted 4 weeks ahead recursively (feeding each week's prediction into the next week's lags) and compared 5 models: `last_week` baseline, `moving_avg_4w` baseline, Exponential Smoothing, Linear Regression, and XGBoost.
3. **Leak-Free Testing, Error Ranges, and Reorder Rule (`src/evaluation.py`, `src/reorder.py`):**
   - Selected the top 30 products using only the first 72 weeks (before the last 32 weeks).
   - Evaluated all 5 models across 6 expanding 4-week backtest windows (weeks 72–95) while leaving the last 8 weeks untouched, then tested each backtest winner **once** on the final 8 weeks without post-hoc tuning.
   - Built 80% forecast ranges from the 10th and 90th percentiles of backtest errors, and calculated `Reorder = max(0, 4-week forecast + 90th percentile of 4-week backtest shortfall - current stock)`.
4. **Customer Segmentation (`src/segmentation.py`):**
   - Scored the 5,852 identified customers `1–5` on Recency, Frequency, and Monetary value into 6 priority-ordered segments (`Champions`, `Loyal`, `New`, `At Risk`, `Lost`, `Needs Attention`).

## Measured Results

### 1. Backtest Comparison (6 × 4-Week Windows, Weeks 72–95)

| Target | Best Model | Best WAPE | Best MAE | 4-Week Avg Baseline WAPE | Last-Week Baseline WAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| Weekly Total Units | `xgboost` | **17.59%** | 17,403.11 | 21.09% | 22.43% |
| Weekly Total Revenue (GBP) | `xgboost` | **19.87%** | £35,256.84 | 23.91% | 26.13% |
| Top 30 Products (Pooled Units) | `moving_avg_4w` | **62.62%** | 251.76 | 62.62% | 75.92% |

### 2. One-Time Final 8-Week Holdout Test (Weeks 96–103, No Tuning)

| Target | Backtest Winner | Holdout WAPE | Holdout MAE | 80% Range Coverage | Baselines (4W Avg / Last Wk WAPE) |
| --- | --- | ---: | ---: | ---: | --- |
| Weekly Total Revenue (GBP) | `xgboost` | **15.32%** | £44,442.19 | 75.0% (`6/8`) | 19.19% / 16.47% |
| Weekly Total Units | `xgboost` | 16.13% | 24,881.83 | 37.5% (`3/8`) | 13.50% / **13.04%** |
| Top 30 Products (Pooled Units) | `moving_avg_4w` | **57.70%** | 273.31 | 75.0% (`180/240`) | 57.70% / 74.74% |

- On total weekly revenue, **XGBoost** beat both baselines in backtesting and on the unseen 8-week holdout (`15.32%` vs `16.47%` and `19.19%`).
- On individual top-30 products, the **4-week moving average** beat per-SKU tree/linear models because individual SKU orders are spiky across only ~70 weekly training points.
- Across 104 complete weeks, net revenue totaled **£18,506,397** across **38,459** orders and **10,501,599** units; **Champions** (25.00% of identified customers) generated **68.86%** of identified customer revenue.

## Limitations

- **Only two years of data:** Two years (Dec 2009 – Dec 2011) gives models very little evidence for yearly seasonal patterns such as the autumn/Christmas peak, which is also why late-2011 unit surges fell outside earlier tree ranges.
- **No inventory or supplier data:** Because the dataset has no stock-on-hand or lead-time columns, users enter current stock manually in the Reorder Planner.
- **No category, promo, or holiday columns:** Forecasts rely purely on historical sales velocity and calendar week/month.
- **Wholesale bulk spikes:** Occasional large wholesale orders and reversals create high per-SKU WAPE at the individual item level.

## Run Locally

The Streamlit app reads only the lightweight CSV/JSON files already committed in `data/processed/`, so it runs directly after cloning:

```powershell
git clone https://github.com/prayag07-spec/DemandLens.git
cd DemandLens
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/app.py
```

To run the unit tests:

```powershell
pytest -v
```

*(Optional)* To rebuild `data/processed/demandlens.db` from scratch, download `online_retail_II.xlsx` from UCI into `data/raw/` and run `python -m src.preprocessing`.

## Project Structure

```text
DemandLens/
├── .streamlit/config.toml        # Light theme config
├── AGENTS.md                       # Project rules and design conventions
├── app/
│   ├── app.py                      # Streamlit entrypoint (st.navigation)
│   └── views/                      # overview, products, customers, forecast, reorder_planner
├── data/
│   ├── raw/                        # Raw Excel workbook (gitignored)
│   └── processed/                  # Small app-ready CSV/JSON summaries (SQLite DB gitignored)
├── notebooks/
│   ├── 01_data_cleaning.ipynb      # Raw sheet inspection and overlap check
│   ├── 02_exploration.ipynb        # 10 SQL query outputs, charts, and 5 findings
│   └── 03_modelling.ipynb          # 5-model backtest and 8-week holdout evaluation
├── sql/analysis_queries.sql        # 10 commented SQLite analysis queries
├── src/
│   ├── preprocessing.py            # Cleaning, overlap removal, weekly aggregation, SQLite export
│   ├── features.py                 # Past-only lag, rolling, and calendar features
│   ├── models.py                   # Baselines, Exponential Smoothing, Linear Regression, XGBoost
│   ├── evaluation.py               # WAPE/MAE, rolling backtest, holdout evaluation, exports
│   ├── segmentation.py             # 1-5 RFM scoring, 6 priority segments, product momentum
│   ├── reorder.py                  # 80% residual intervals and 90th-pct shortfall reorder rule
│   └── theme.py                    # Shared color palette and Matplotlib chart styling
├── tests/                          # pytest suite (preprocessing, features, evaluation, reorder)
├── requirements.txt                # Pinned Python dependencies (Python 3.12+)
└── README.md
```
