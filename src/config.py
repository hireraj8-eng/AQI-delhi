"""Central configuration for Delhi AQI Trend Analysis and Forecasting project."""

from __future__ import annotations

import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LIVE_DATA_DIR = DATA_DIR / "live"

RAW_DATASET_NAME = "Delhi_AQI_Combined_All_Pollutants_2015-2026.csv"
RAW_DATA_PATH = RAW_DATA_DIR / RAW_DATASET_NAME

CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "delhi_aqi_cleaned.csv"
TS_DATA_PATH = PROCESSED_DATA_DIR / "delhi_aqi_ts.csv"
QUALITY_REPORT_JSON = PROCESSED_DATA_DIR / "data_quality_report.json"

LIVE_READINGS_PATH = LIVE_DATA_DIR / "live_aqi_readings.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATA_QUALITY_REPORT_MD = REPORTS_DIR / "Data_Quality_Report.md"

LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE_PATH = LOGS_DIR / "project.log"

# Official CPCB India National Air Quality Index (NAQI) Categories
CPCB_AQI_CATEGORIES = [
    {"category": "Good", "min": 0, "max": 50, "color": "#00B050", "health_impact": "Minimal impact"},
    {"category": "Satisfactory", "min": 51, "max": 100, "color": "#92D050", "health_impact": "Minor breathing discomfort to sensitive people"},
    {"category": "Moderate", "min": 101, "max": 200, "color": "#FFFF00", "health_impact": "Breathing discomfort to people with lung, asthma and heart diseases"},
    {"category": "Poor", "min": 201, "max": 300, "color": "#FF9900", "health_impact": "Breathing discomfort to most people on prolonged exposure"},
    {"category": "Very Poor", "min": 301, "max": 400, "color": "#FF0000", "health_impact": "Respiratory illness on prolonged exposure"},
    {"category": "Severe", "min": 401, "max": 500, "color": "#C00000", "health_impact": "Affects healthy people and seriously impacts those with existing diseases"},
]

POLLUTANT_COLUMNS = [
    "PM2_5_ug_m3",
    "PM10_ug_m3",
    "O3_Value",
    "CO_Value",
    "SO2_Value",
    "NO2_Value",
]

HOURS_COLUMNS = [
    "PM2_5_Hours_Measured",
    "PM10_Hours_Measured",
    "O3_Hours_Measured",
    "CO_Hours_Measured",
    "SO2_Hours_Measured",
    "NO2_Hours_Measured",
]

DELHI_SEASONS = {
    1: "Winter",
    2: "Winter",
    3: "Spring/Pre-Monsoon",
    4: "Summer/Pre-Monsoon",
    5: "Summer/Pre-Monsoon",
    6: "Monsoon",
    7: "Monsoon",
    8: "Monsoon",
    9: "Post-Monsoon/Transition",
    10: "Post-Monsoon",
    11: "Post-Monsoon",
    12: "Winter",
}


def get_logger(name: str) -> logging.Logger:
    """Create or retrieve a configured project logger writing to logs/project.log."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        fh = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def classify_cpcb_aqi(aqi_value: float | None) -> str | None:
    """Classify numeric AQI into official CPCB NAQI category."""
    if aqi_value is None or (isinstance(aqi_value, float) and aqi_value != aqi_value):
        return None
    val = round(float(aqi_value))
    if val <= 50:
        return "Good"
    if val <= 100:
        return "Satisfactory"
    if val <= 200:
        return "Moderate"
    if val <= 300:
        return "Poor"
    if val <= 400:
        return "Very Poor"
    return "Severe"
