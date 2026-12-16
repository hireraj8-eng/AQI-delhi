"""Future AQI Forecasting Utility (1-day, 3-day, 7-day horizons) using saved models."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_METADATA_PATH, MODELS_DIR, TS_DATA_PATH, classify_cpcb_aqi, get_logger
from src.forecasting.rf_model import recursive_rf_forecast
from src.preprocessing import load_ts_data

logger = get_logger(__name__)

VALID_MODELS = {"ARIMA", "SARIMA", "Random Forest"}


def _load_metadata(metadata_path: Path | str = MODEL_METADATA_PATH) -> dict[str, Any]:
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def forecast_future_aqi(
    model_name: str,
    horizon: int = 7,
    ts_path: Path | str = TS_DATA_PATH,
    models_dir: Path | str = MODELS_DIR,
) -> pd.DataFrame:
    """
    Generate 1-day, 3-day, or 7-day future AQI forecasts beyond the last observed date.
    Never presents predictions as actual measured AQI values.
    """
    if model_name not in VALID_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {sorted(VALID_MODELS)}.")
    if horizon < 1 or horizon > 30:
        raise ValueError("Forecast horizon must be between 1 and 30 days.")

    models_dir = Path(models_dir)
    ts_df = load_ts_data(ts_path)
    aqi_series = ts_df["AQI"].astype(float)
    last_date = aqi_series.index.max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    lower_ci: np.ndarray | None = None
    upper_ci: np.ndarray | None = None

    if model_name == "ARIMA":
        model = joblib.load(models_dir / "arima_model.pkl")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = model.get_forecast(steps=horizon)
        preds = np.clip(fc.predicted_mean.values, 0.0, 500.0)
        ci = fc.conf_int(alpha=0.05)
        lower_ci = np.clip(ci.iloc[:, 0].values, 0.0, 500.0)
        upper_ci = np.clip(ci.iloc[:, 1].values, 0.0, 500.0)

    elif model_name == "SARIMA":
        model = joblib.load(models_dir / "sarima_model.pkl")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = model.get_forecast(steps=horizon)
        preds = np.clip(fc.predicted_mean.values, 0.0, 500.0)
        ci = fc.conf_int(alpha=0.05)
        lower_ci = np.clip(ci.iloc[:, 0].values, 0.0, 500.0)
        upper_ci = np.clip(ci.iloc[:, 1].values, 0.0, 500.0)

    else:  # Random Forest
        model = joblib.load(models_dir / "random_forest_model.pkl")
        meta = _load_metadata(models_dir / "model_metadata.json")
        feat_cols = meta["models"]["Random Forest"].get("feature_columns")
        fc_series = recursive_rf_forecast(model, aqi_series, horizon=horizon, feature_columns=feat_cols)
        preds = fc_series.values
        # Empirical +/- 1.96 * test RMSE band scaled by sqrt(step)
        test_rmse = float(meta["models"]["Random Forest"]["test_metrics_1step"]["rmse"])
        steps = np.sqrt(np.arange(1, horizon + 1))
        lower_ci = np.clip(preds - 1.96 * test_rmse * (steps / steps[0] * 0.6 + 0.4), 0.0, 500.0)
        upper_ci = np.clip(preds + 1.96 * test_rmse * (steps / steps[0] * 0.6 + 0.4), 0.0, 500.0)

    out = pd.DataFrame(
        {
            "Forecast_Date": future_dates,
            "Model_Used": model_name,
            "Predicted_AQI": np.round(preds, 1),
            "Predicted_Category": [classify_cpcb_aqi(v) for v in preds],
            "Lower_95_CI": np.round(lower_ci, 1) if lower_ci is not None else np.nan,
            "Upper_95_CI": np.round(upper_ci, 1) if upper_ci is not None else np.nan,
            "Is_Forecast": True,
        }
    )
    return out
