# AQI Analytics, Pattern Discovery & Future ML Forecasting

A Python machine learning project to **analyze air quality (AQI) datasets**, **discover hidden environmental & temporal patterns**, and **forecast future AQI levels** with calibrated confidence bands and a self-contained HTML dashboard.

## Features

1. **Data Ingestion & Validation (`src/aqi_ml/data_loader.py`)**
   - Supports flexible CSV column aliases (`timestamp`/`date`/`datetime`, `pm2_5`/`pm25`, `temp`, `rh`, `ws`, etc.).
   - Automatically computes US-EPA PM2.5 AQI when an `aqi` column is missing.
   - Includes `generate_sample_aqi_data` for realistic multi-month hourly air-quality + weather datasets.

2. **Unsupervised ML & Pattern Discovery (`src/aqi_ml/patterns.py`)**
   - **K-Means Regime Clustering** (k-means++ + silhouette optimization) to group hours into regimes such as *Clean Breezy*, *Traffic & NO2 Peak*, and *Stagnant Severe Episode*.
   - **PCA (SVD)** to identify the main pollutant/weather axes driving variance.
   - **Temporal Mining**: hourly diurnal cycles, weekday vs. weekend effects, monthly trends, Pearson correlations, lag autocorrelations, and rolling z-score spike episode detection.

3. **Supervised ML Forecasting (`src/aqi_ml/models.py`)**
   - Leak-free lag, rolling, cyclical calendar, and stagnation features (`src/aqi_ml/features.py`).
   - Chronological train/test benchmarking of **Persistence Baseline**, **Ridge Regression**, and **Gradient Boosted Regression Trees**.
   - Recursive multi-step future forecasting (`forecast_future`) with 80% / 95% confidence bands and EPA health categories.

4. **Interactive Visual Report (`src/aqi_ml/report.py`)**
   - Generates a standalone `aqi_report.html` with inline SVG charts (observed + forecast ribbon, 24h diurnal curve, feature importances, correlations, regime table, and episodes).

## Quickstart

Run from the project root (`aqi-analytics-ml/`):

```powershell
$env:PYTHONPATH = "src"
python -m aqi_ml run-all --out-dir outputs
```

Or analyze your own CSV dataset:

```powershell
$env:PYTHONPATH = "src"
python -m aqi_ml run-all --data path\to\your_aqi.csv --horizon 72 --out-dir outputs
```

### Individual CLI Commands

- `python -m aqi_ml generate-data --hours 2880 --output data/sample_aqi.csv`
- `python -m aqi_ml analyze --data data/sample_aqi.csv --output outputs/patterns.json`
- `python -m aqi_ml train --data data/sample_aqi.csv --model-out outputs/aqi_model.json`
- `python -m aqi_ml forecast --data data/sample_aqi.csv --model outputs/aqi_model.json --horizon 48 --output outputs/forecast.csv`

### Expected CSV Columns

Minimum required:
- A timestamp column (`timestamp`, `datetime`, `date`, or `time`)
- Either `aqi` or `pm2_5` (`pm25`)

Optional columns (automatically used for pattern discovery & forecasting when present):
- `pm10`, `no2`, `so2`, `co`, `o3`, `temperature`, `humidity`, `wind_speed`

## Running Tests

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```
