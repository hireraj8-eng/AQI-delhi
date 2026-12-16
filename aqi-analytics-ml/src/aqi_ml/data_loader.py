"""Data loading, validation, EPA AQI calculation, and synthetic dataset generation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

AQI_CATEGORIES: list[tuple[int, int, str, str]] = [
    (0, 50, "Good", "#22c55e"),
    (51, 100, "Moderate", "#eab308"),
    (101, 150, "Unhealthy for Sensitive Groups", "#f97316"),
    (151, 200, "Unhealthy", "#ef4444"),
    (201, 300, "Very Unhealthy", "#a855f7"),
    (301, 500, "Hazardous", "#7f1d1d"),
]

# US EPA PM2.5 24h breakpoints: (C_low, C_high, I_low, I_high)
_PM25_BREAKPOINTS: list[tuple[float, float, int, int]] = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 400),
    (325.5, 500.4, 401, 500),
]

COLUMN_ALIASES: dict[str, str] = {
    "date": "timestamp",
    "datetime": "timestamp",
    "time": "timestamp",
    "ts": "timestamp",
    "pm25": "pm2_5",
    "pm2.5": "pm2_5",
    "pm_2_5": "pm2_5",
    "temp": "temperature",
    "temp_c": "temperature",
    "rh": "humidity",
    "relative_humidity": "humidity",
    "wind": "wind_speed",
    "windspeed": "wind_speed",
    "ws": "wind_speed",
}

NUMERIC_CANDIDATES = [
    "aqi",
    "pm2_5",
    "pm10",
    "no2",
    "so2",
    "co",
    "o3",
    "temperature",
    "humidity",
    "wind_speed",
]


def aqi_category(aqi_value: float) -> str:
    """Return the US-EPA AQI health category label for a numeric AQI value."""
    val = int(round(max(0.0, float(aqi_value))))
    for low, high, label, _ in AQI_CATEGORIES:
        if low <= val <= high:
            return label
    return "Hazardous"


def aqi_color(aqi_value: float) -> str:
    """Return a hex color representing the AQI severity tier."""
    val = int(round(max(0.0, float(aqi_value))))
    for low, high, _, color in AQI_CATEGORIES:
        if low <= val <= high:
            return color
    return "#7f1d1d"


def compute_epa_aqi_pm25(pm25: np.ndarray | pd.Series | float) -> np.ndarray | float:
    """Compute US-EPA AQI sub-index from PM2.5 concentration (ug/m^3)."""
    scalar = np.isscalar(pm25)
    arr = np.asarray(pm25, dtype=float)
    truncated = np.floor(np.clip(arr, 0.0, 500.4) * 10.0) / 10.0
    out = np.full_like(truncated, 500.0, dtype=float)

    for c_low, c_high, i_low, i_high in _PM25_BREAKPOINTS:
        mask = (truncated >= c_low) & (truncated <= c_high)
        out[mask] = ((i_high - i_low) / (c_high - c_low)) * (truncated[mask] - c_low) + i_low

    out = np.round(out)
    return float(out.item()) if scalar else out


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        renamed[col] = COLUMN_ALIASES.get(key, key)
    return df.rename(columns=renamed)


def load_aqi_data(csv_path: str | Path) -> pd.DataFrame:
    """Load an AQI CSV file, normalize schema, impute gaps, and compute AQI if missing."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    df = _standardize_columns(df)
    if "timestamp" not in df.columns:
        raise ValueError(
            "CSV must contain a time column (timestamp, datetime, date, or time)."
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    for col in NUMERIC_CANDIDATES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "aqi" not in df.columns:
        if "pm2_5" in df.columns:
            df["aqi"] = compute_epa_aqi_pm25(df["pm2_5"].ffill().bfill())
        else:
            raise ValueError("CSV must contain either an 'aqi' or 'pm2_5' column.")

    # Interpolate small sensor gaps using time order, then edge-fill remaining NaNs.
    numeric_cols = [c for c in NUMERIC_CANDIDATES if c in df.columns]
    for col in numeric_cols:
        df[col] = df[col].interpolate(method="linear", limit_direction="both")
        df[col] = df[col].ffill().bfill()
        if col != "temperature":
            df[col] = df[col].clip(lower=0.0)

    df["aqi"] = df["aqi"].clip(lower=0.0, upper=500.0)
    return df


def generate_sample_aqi_data(
    hours: int = 24 * 120,
    start: str = "2026-06-01 00:00:00",
    seed: int = 42,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate realistic hourly air-quality & meteorology data with embedded patterns.

    Embedded patterns for ML discovery & forecasting:
    - Seasonal baseline drift over months
    - Bi-modal diurnal traffic cycle (morning 8-10h and evening 18-22h peaks)
    - Weekday vs. weekend emissions drop
    - Weather dispersion effect (low wind + temperature inversion traps PM2.5/NO2)
    - Occasional multi-day stagnation/dust pollution episodes
    """
    if hours < 72:
        raise ValueError("hours must be at least 72 for lag/rolling feature generation.")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start, periods=hours, freq="1h")
    t = np.arange(hours, dtype=float)
    hour_of_day = timestamps.hour.to_numpy(dtype=float)
    day_of_week = timestamps.dayofweek.to_numpy(dtype=float)

    # Meteorology
    seasonal_temp = 24.0 + 7.0 * np.sin(2 * np.pi * t / (24 * 180) - 0.5)
    diurnal_temp = 5.5 * np.sin(2 * np.pi * (hour_of_day - 9.0) / 24.0)
    temperature = seasonal_temp + diurnal_temp + rng.normal(0.0, 1.3, hours)

    humidity = np.clip(
        68.0 - 1.6 * (temperature - 22.0) + rng.normal(0.0, 5.5, hours),
        18.0,
        96.0,
    )

    # Multi-day synoptic weather regimes (stagnant vs windy)
    synoptic = np.zeros(hours)
    for i in range(1, hours):
        synoptic[i] = 0.96 * synoptic[i - 1] + rng.normal(0.0, 0.35)
    wind_speed = np.clip(
        3.4 + 1.4 * np.sin(2 * np.pi * (hour_of_day - 13.0) / 24.0) - synoptic + rng.normal(0.0, 0.6, hours),
        0.3,
        14.0,
    )

    # Traffic & diurnal emissions
    morning_peak = np.exp(-0.5 * ((hour_of_day - 8.5) / 2.0) ** 2)
    evening_peak = np.exp(-0.5 * ((hour_of_day - 19.5) / 2.6) ** 2)
    weekend_factor = np.where(day_of_week >= 5, 0.78, 1.0)
    traffic = (0.55 + 0.65 * morning_peak + 0.85 * evening_peak) * weekend_factor

    # Occasional pollution episodes (stagnation / regional smoke)
    episode = np.zeros(hours)
    for ep_start in rng.choice(np.arange(48, hours - 72), size=max(2, hours // 600), replace=False):
        duration = int(rng.integers(24, 60))
        strength = float(rng.uniform(25.0, 65.0))
        idx = np.arange(duration)
        bell = np.exp(-0.5 * ((idx - duration / 2.0) / (duration / 4.0)) ** 2)
        episode[ep_start : ep_start + duration] += strength * bell

    # Autoregressive persistence in particulate matter
    dispersion = np.clip(3.2 / (wind_speed + 0.7), 0.35, 3.2)
    pm25_drive = (
        12.0
        + 14.0 * traffic * dispersion
        + 0.25 * np.maximum(humidity - 55.0, 0.0)
        + 0.75 * episode
    )
    pm2_5 = np.zeros(hours)
    pm2_5[0] = pm25_drive[0]
    for i in range(1, hours):
        pm2_5[i] = 0.72 * pm2_5[i - 1] + 0.28 * pm25_drive[i] + rng.normal(0.0, 2.8)
    pm2_5 = np.clip(pm2_5, 3.0, 280.0)

    pm10 = np.clip(
        1.55 * pm2_5 + 12.0 * traffic + 0.35 * episode + rng.normal(0.0, 4.5, hours),
        6.0,
        420.0,
    )
    no2 = np.clip(
        10.0 + 28.0 * traffic * np.clip(dispersion, 0.5, 2.2) + rng.normal(0.0, 3.5, hours),
        4.0,
        160.0,
    )
    so2 = np.clip(
        5.0 + 0.14 * pm2_5 + 4.0 * (1.0 - (day_of_week >= 5) * 0.25) + rng.normal(0.0, 1.8, hours),
        1.5,
        85.0,
    )
    co = np.clip(
        0.25 + 0.022 * no2 + 0.006 * pm2_5 + rng.normal(0.0, 0.08, hours),
        0.1,
        5.5,
    )
    # Ozone peaks in afternoon sunlight and drops when NO2 titrates it
    sunlight = np.maximum(0.0, np.sin(np.pi * (hour_of_day - 6.0) / 14.0))
    o3 = np.clip(
        18.0 + 38.0 * sunlight * np.clip((temperature - 10.0) / 20.0, 0.3, 1.5) - 0.15 * no2 + rng.normal(0.0, 3.5, hours),
        4.0,
        140.0,
    )

    aqi = compute_epa_aqi_pm25(pm2_5)
    # Slight contribution when ozone or PM10 spikes
    o3_sub = np.clip((o3 - 30.0) * 1.15, 0.0, 220.0)
    aqi = np.clip(np.maximum(aqi, o3_sub), 0.0, 500.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "pm2_5": np.round(pm2_5, 2),
            "pm10": np.round(pm10, 2),
            "no2": np.round(no2, 2),
            "so2": np.round(so2, 2),
            "co": np.round(co, 3),
            "o3": np.round(o3, 2),
            "temperature": np.round(temperature, 2),
            "humidity": np.round(humidity, 2),
            "wind_speed": np.round(wind_speed, 2),
            "aqi": np.round(aqi, 1),
        }
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df
