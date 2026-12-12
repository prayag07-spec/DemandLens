# DemandLens

Weekly sales forecasting and reorder web app built on the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset (prices in GBP).

## Project Structure

```text
DemandLens/
├── .streamlit/config.toml
├── app/
│   ├── app.py
│   └── views/{overview,products,customers,forecast,reorder_planner}.py
├── data/
│   ├── raw/            # Raw Excel dataset (ignored in Git)
│   └── processed/      # Cleaned tables and SQLite database
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_exploration.ipynb
│   └── 03_modelling.ipynb
├── sql/analysis_queries.sql
├── src/{__init__,preprocessing,features,models,evaluation,segmentation,reorder,theme}.py
├── tests/test_{preprocessing,features,evaluation,reorder}.py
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
