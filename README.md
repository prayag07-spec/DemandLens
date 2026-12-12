# DemandLens

E-commerce sales forecasting and inventory reorder web application built on the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset.

## Project Structure

```text
DemandLens/
├── data/
│   ├── raw/            # Raw Excel dataset (ignored in Git)
│   └── processed/      # Cleaned tables and SQLite database
├── notebooks/          # 01_cleaning, 02_eda, 03_modelling
├── sql/                # SQLite analysis queries
├── src/                # preprocessing, features, forecasting, evaluation
├── app/                # Streamlit app (app.py)
├── tests/              # Unit tests
├── requirements.txt
└── README.md
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the UCI Online Retail II workbook (`online_retail_II.xlsx`) into `data/raw/`.

## Known Limitations

- The dataset spans roughly two years (December 2009 to December 2011), which gives models limited evidence for yearly seasonal patterns such as holiday peaks.
