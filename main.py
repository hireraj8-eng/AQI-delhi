"""Main entry point to run the complete Delhi AQI pipeline end-to-end."""

from __future__ import annotations

import argparse

from src.config import get_logger
from src.eda import run_eda
from src.evaluation import train_and_evaluate_all
from src.forecasting import forecast_future_aqi
from src.live_data import fetch_live_delhi_aqi
from src.preprocessing import run_preprocessing
from src.time_series import run_time_series_analysis

logger = get_logger("main")


def main() -> None:
    parser = argparse.ArgumentParser(description="Delhi AQI Trend Analysis & Forecasting Pipeline")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training and reuse saved models")
    parser.add_argument("--fetch-live", action="store_true", help="Optionally fetch live readings from Open-Meteo API")
    args = parser.parse_args()

    logger.info("=== Step 1: Data Preprocessing & Quality Report ===")
    run_preprocessing()

    logger.info("=== Step 2: Exploratory Data Analysis (EDA) ===")
    run_eda()

    logger.info("=== Step 3: Statistical Time Series Analysis ===")
    run_time_series_analysis()

    if not args.skip_train:
        logger.info("=== Step 4: Model Training, Evaluation & Comparison ===")
        meta = train_and_evaluate_all()
        logger.info("Best model selected: %s", meta["best_model"])

    logger.info("=== Step 5: Generate Sample 7-Day Future Forecast ===")
    fc = forecast_future_aqi("Random Forest", horizon=7)
    logger.info("7-Day Forecast generated:\n%s", fc[["Forecast_Date", "Predicted_AQI", "Predicted_Category"]].to_string(index=False))

    if args.fetch_live:
        logger.info("=== Step 6: Optional Live AQI Collection ===")
        res = fetch_live_delhi_aqi()
        if res["success"]:
            logger.info("Live AQI readings saved to %s", res["saved_path"])
        else:
            logger.warning("Live AQI API unavailable: %s", res.get("error"))

    logger.info("Pipeline completed successfully. Launch dashboard with: python -m streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
