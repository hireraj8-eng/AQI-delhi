"""AQI Analytics, Pattern Discovery, and Future Forecasting ML Package."""

from .data_loader import (
    AQI_CATEGORIES,
    aqi_category,
    compute_epa_aqi_pm25,
    generate_sample_aqi_data,
    load_aqi_data,
)
from .features import build_feature_matrix
from .models import (
    GradientBoostingRegressor,
    RidgeRegressor,
    evaluate_predictions,
    forecast_future,
    train_and_compare_models,
)
from .patterns import discover_patterns

__all__ = [
    "AQI_CATEGORIES",
    "GradientBoostingRegressor",
    "RidgeRegressor",
    "aqi_category",
    "build_feature_matrix",
    "compute_epa_aqi_pm25",
    "discover_patterns",
    "evaluate_predictions",
    "forecast_future",
    "generate_sample_aqi_data",
    "load_aqi_data",
    "train_and_compare_models",
]
