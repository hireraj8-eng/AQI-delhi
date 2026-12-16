"""Feature engineering for AQI time-series forecasting without target leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LAGS = (1, 2, 3, 6, 12, 24)
EXOGENOUS_COLS = ("pm2_5", "pm10", "no2", "so2", "co", "o3", "temperature", "humidity", "wind_speed")


def infer_step_hours(timestamps: pd.Series) -> float:
    """Infer the median sampling interval in hours from a sorted timestamp series."""
    if len(timestamps) < 2:
        return 1.0
    diffs = timestamps.diff().dropna().dt.total_seconds() / 3600.0
    positive = diffs[diffs > 0]
    if positive.empty:
        return 1.0
    return float(positive.median())


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar and time-of-day features from timestamp."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    hour = ts.dt.hour.to_numpy(dtype=float)
    dow = ts.dt.dayofweek.to_numpy(dtype=float)
    month = ts.dt.month.to_numpy(dtype=float)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
    out["is_weekend"] = (dow >= 5.0).astype(float)
    return out


def build_feature_matrix(
    df: pd.DataFrame,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    drop_na: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct leak-free forecasting features from AQI history, calendar, and lagged drivers.

    All lag and rolling features strictly use past observations (t-1 or earlier) so
    predicting `aqi` at step t never leaks current-step target information.
    """
    work = df.sort_values("timestamp").reset_index(drop=True)
    work = add_calendar_features(work)

    feature_cols: list[str] = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
    ]

    for lag in lags:
        col = f"aqi_lag_{lag}"
        work[col] = work["aqi"].shift(lag)
        feature_cols.append(col)

    past_aqi = work["aqi"].shift(1)
    work["aqi_roll_mean_6"] = past_aqi.rolling(window=6, min_periods=3).mean()
    work["aqi_roll_std_6"] = past_aqi.rolling(window=6, min_periods=3).std().fillna(0.0)
    work["aqi_roll_mean_24"] = past_aqi.rolling(window=24, min_periods=6).mean()
    work["aqi_roll_max_24"] = past_aqi.rolling(window=24, min_periods=6).max()
    work["aqi_diff_1"] = work["aqi"].shift(1) - work["aqi"].shift(2)
    work["aqi_diff_3"] = work["aqi"].shift(1) - work["aqi"].shift(4)

    feature_cols.extend(
        [
            "aqi_roll_mean_6",
            "aqi_roll_std_6",
            "aqi_roll_mean_24",
            "aqi_roll_max_24",
            "aqi_diff_1",
            "aqi_diff_3",
        ]
    )

    # Include 1-step lagged pollutant and weather indicators when present
    for exo in EXOGENOUS_COLS:
        if exo in work.columns:
            lag_col = f"{exo}_lag_1"
            work[lag_col] = work[exo].shift(1)
            feature_cols.append(lag_col)

    if "wind_speed" in work.columns and "humidity" in work.columns:
        work["stagnation_index_lag_1"] = (work["humidity"].shift(1) / 100.0) / (
            work["wind_speed"].shift(1) + 0.5
        )
        feature_cols.append("stagnation_index_lag_1")

    if drop_na:
        work = work.dropna(subset=feature_cols + ["aqi"]).reset_index(drop=True)

    return work, feature_cols
