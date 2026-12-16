# Delhi Air Quality Index (AQI) Trend Analysis and Forecasting Using Time Series and Machine Learning

A complete end-to-end Data Science, Time Series Analysis, and Machine Learning project built in Python using **12 years of historical Delhi daily AQI and pollutant observations (2015–2026)**, featuring **ARIMA**, **SARIMA**, **Random Forest Regressor**, an isolated optional **Live AQI Monitoring** module, automated tests, college documentation, and an interactive **Streamlit** dashboard.

---

## Project Folder Structure

```text
Delhi_AQI_Project/
├── data/
│   ├── raw/                  # Untouched historical CSV (Delhi_AQI_Combined_All_Pollutants_2015-2026.csv)
│   ├── processed/            # Cleaned dataset, continuous TS dataset, and data_quality_report.json
│   └── live/                 # Isolated live API readings (live_aqi_readings.csv)
├── notebooks/                # Jupyter Notebook (Delhi_AQI_End_to_End_Analysis.ipynb)
├── models/                   # Saved .pkl models & model_metadata.json
├── src/
│   ├── config.py             # Paths, CPCB NAQI categories, seasons, logging
│   ├── preprocessing/        # Data inspection, cleaning, audit flags, quality report
│   ├── eda/                  # Exploratory Data Analysis charts & summary
│   ├── time_series/          # ADF tests, ACF/PACF, decomposition, rolling statistics
│   ├── forecasting/          # ARIMA, SARIMA, Random Forest & multi-horizon predictor
│   ├── evaluation/           # Chronological split, MAE/RMSE/R2 evaluation, comparison
│   └── live_data/            # Optional Open-Meteo Air Quality API collector
├── dashboard/
│   └── app.py                # Multi-page Streamlit interactive dashboard
├── reports/
│   ├── figures/              # 16 high-resolution PNG visualizations + architecture diagram
│   ├── Data_Quality_Report.md
│   ├── Project_Report.md     # Full 18-section academic project report
│   ├── Presentation_Outline.md
│   └── Viva_Questions_and_Answers.md
├── tests/                    # Pytest suite for preprocessing & forecasting
├── logs/                     # Execution logs (project.log)
├── main.py                   # End-to-end CLI pipeline runner
├── requirements.txt
└── README.md
```

---

## Key Verified Results (2015–2026)

- **Dataset Scope:** 4,366 daily records (`2015-01-01` to `2026-12-14`), 16 raw columns, 0 duplicate records.
- **Continuous Modeling Series (`AQI_ts`):** 4,246 days (`2015-05-01` to `2026-12-14`); 120 pre-reporting leading missing days (`Jan–Apr 2015`) excluded rather than zero-filled or backfilled; 29 internal short gaps (`0.68%`, max gap 5 days) linearly interpolated by time with `AQI_is_imputed` audit flags.
- **Observed AQI Summary (4,217 observed days):** Mean = `212.17` (*Poor*), Median = `199.0`, Min = `41.0` (*Good*), Max = `497.0` (*Severe*).
- **Strongest Correlations with AQI:** `PM10` (`r = 0.923`), `PM2.5` (`r = 0.914`), `NO2` (`r = 0.745`).
- **Chronological Test Evaluation (`2025-12-15` to `2026-12-14`, 365 days):**
  - **Random Forest** (`n_estimators=400, min_samples_leaf=4`): **1-Step MAE = 28.254, RMSE = 39.269, R² = 0.8103** | 7-Day Rolling RMSE = 64.992 (**Best Model**)
  - **SARIMA(2, 1, 2) × (1, 0, 1, 7):** 1-Step MAE = 29.326, RMSE = 39.692, R² = 0.8062 | 7-Day Rolling RMSE = 67.808
  - **ARIMA(2, 1, 2):** 1-Step MAE = 29.340, RMSE = 39.742, R² = 0.8057 | 7-Day Rolling RMSE = 67.640

---

## Instructions to Run on Windows (VS Code)

1. Open the `Delhi_AQI_Project` folder in **VS Code**.
2. Open a PowerShell terminal in VS Code and install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the end-to-end pipeline (reuses/regenerates processed data, EDA, TS analysis, trained models, and optionally fetches live readings):
   ```powershell
   python main.py --fetch-live
   ```
   *(To skip retraining and reuse saved `.pkl` models: `python main.py --skip-train`)*
4. Run the automated test suite:
   ```powershell
   python -m pytest -v
   ```
5. Launch the interactive Streamlit dashboard:
   ```powershell
   python -m streamlit run dashboard/app.py
   ```
   Then open the displayed local URL (typically `http://localhost:8501`) in your browser.
