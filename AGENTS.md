# DemandLens: weekly sales forecasting and reorder app (UCI Online Retail II)
Rules
- Do only the current task. Wait for my approval of your plan.
- Stack: Python, Pandas, NumPy, SQLite, Matplotlib, scikit-learn, XGBoost, statsmodels, Streamlit, pytest.
- Short readable functions with docstrings. Use the file names below.
- Time series: past data only, never shuffle. Never invent results. Currency GBP.
- Never commit data/raw.
- On errors, explain the cause and make the smallest fix.
- After each task: run tests, commit, explain the code simply and ask me 3 interview questions (chat only).
Files
data/{raw,processed}/, notebooks/{01_data_cleaning,02_exploration,03_modelling}.ipynb, sql/analysis_queries.sql, src/{__init__,preprocessing,features,models,evaluation,segmentation,reorder,theme}.py, app/app.py, app/views/{overview,products,customers,forecast,reorder_planner}.py, tests/test_{preprocessing,features,evaluation,reorder}.py, .streamlit/config.toml, requirements.txt, README.md, .gitignore
Design
Light theme: background #FAFAF7, cards #FFFFFF, text #1E1B4B, actual #0F766E, forecast #D97706 dashed with 20% range, warning #B91C1C. Sans serif, wide layout, sidebar, metric cards above charts. Charts: title, axis labels, no top/right border, light horizontal grid. No emojis or gradients.
