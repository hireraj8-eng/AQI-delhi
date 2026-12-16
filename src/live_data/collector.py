"""Live AQI Collector using Open-Meteo Air Quality API (optional, isolated from historical data)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import LIVE_DATA_DIR, LIVE_READINGS_PATH, classify_cpcb_aqi, get_logger

logger = get_logger(__name__)

OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Representative Delhi coordinates for city-level & zone-level grid queries
DELHI_QUERY_LOCATIONS = [
    {"name": "Delhi (City Center / ITO)", "lat": 28.6289, "lon": 77.2410, "level": "City-level (CAMS Grid)"},
    {"name": "Anand Vihar (East Delhi)", "lat": 28.6469, "lon": 77.3164, "level": "Zone-level Grid (Not physical CAAQMS station)"},
    {"name": "R.K. Puram (South Delhi)", "lat": 28.5633, "lon": 77.1869, "level": "Zone-level Grid (Not physical CAAQMS station)"},
    {"name": "Rohini (North-West Delhi)", "lat": 28.7325, "lon": 77.1199, "level": "Zone-level Grid (Not physical CAAQMS station)"},
]

# Official CPCB India NAQI 24-hr / 8-hr breakpoints: (C_low, C_high, I_low, I_high)
_CPCB_BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "PM2_5": [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300), (120, 250, 301, 400), (250, 500, 401, 500)],
    "PM10": [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300), (350, 430, 301, 400), (430, 600, 401, 500)],
    "NO2": [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300), (280, 400, 301, 400), (400, 800, 401, 500)],
    "SO2": [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200), (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2400, 401, 500)],
    "O3": [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200), (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500)],
    "CO_mg_m3": [(0, 1.0, 0, 50), (1.0, 2.0, 51, 100), (2.0, 10.0, 101, 200), (10.0, 17.0, 201, 300), (17.0, 34.0, 301, 400), (34.0, 50.0, 401, 500)],
}


def _piecewise_subindex(conc: float | None, table: list[tuple[float, float, int, int]]) -> float | None:
    if conc is None or conc < 0:
        return None
    for c_lo, c_hi, i_lo, i_hi in table:
        if conc <= c_hi:
            if c_hi == c_lo:
                return float(i_hi)
            return ((i_hi - i_lo) / (c_hi - c_lo)) * (conc - c_lo) + i_lo
    return 500.0


def compute_cpcb_subindex_aqi(
    pm25: float | None,
    pm10: float | None,
    no2: float | None = None,
    so2: float | None = None,
    o3: float | None = None,
    co_ug_m3: float | None = None,
) -> tuple[float | None, str | None]:
    """
    Estimate India NAQI using CPCB's official max-subindex method (never simple averaging).
    Requires PM2.5 or PM10 plus at least 3 valid pollutant sub-indices.
    """
    co_mg = co_ug_m3 / 1000.0 if co_ug_m3 is not None else None
    subindices = {
        "PM2.5": _piecewise_subindex(pm25, _CPCB_BREAKPOINTS["PM2_5"]),
        "PM10": _piecewise_subindex(pm10, _CPCB_BREAKPOINTS["PM10"]),
        "NO2": _piecewise_subindex(no2, _CPCB_BREAKPOINTS["NO2"]),
        "SO2": _piecewise_subindex(so2, _CPCB_BREAKPOINTS["SO2"]),
        "O3": _piecewise_subindex(o3, _CPCB_BREAKPOINTS["O3"]),
        "CO": _piecewise_subindex(co_mg, _CPCB_BREAKPOINTS["CO_mg_m3"]),
    }
    valid = {k: v for k, v in subindices.items() if v is not None}
    if len(valid) < 3 or ("PM2.5" not in valid and "PM10" not in valid):
        return None, None
    dominant = max(valid, key=lambda k: valid[k])
    return round(valid[dominant], 1), dominant


def fetch_live_delhi_aqi(
    save_path: Path | str = LIVE_READINGS_PATH,
    timeout: int = 12,
) -> dict[str, Any]:
    """
    Fetch current air quality observations for Delhi from Open-Meteo Air Quality API.
    Stores fetched records in data/live/live_aqi_readings.csv without touching historical data.
    Returns status dict with 'success', 'records', and 'error' (if offline/unavailable).
    """
    LIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_path = Path(save_path)
    fetched_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    records: list[dict[str, Any]] = []

    try:
        for loc in DELHI_QUERY_LOCATIONS:
            params = {
                "latitude": loc["lat"],
                "longitude": loc["lon"],
                "current": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi,european_aqi",
                "timezone": "Asia/Kolkata",
            }
            resp = requests.get(OPEN_METEO_AQ_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            cur = payload.get("current", {})

            pm25 = cur.get("pm2_5")
            pm10 = cur.get("pm10")
            no2 = cur.get("nitrogen_dioxide")
            so2 = cur.get("sulphur_dioxide")
            o3 = cur.get("ozone")
            co_ug = cur.get("carbon_monoxide")
            cpcb_est, dom = compute_cpcb_subindex_aqi(pm25, pm10, no2, so2, o3, co_ug)

            records.append(
                {
                    "location_name": loc["name"],
                    "measurement_level": loc["level"],
                    "latitude": payload.get("latitude", loc["lat"]),
                    "longitude": payload.get("longitude", loc["lon"]),
                    "api_timestamp_ist": cur.get("time"),
                    "fetched_at_utc": fetched_utc,
                    "source": "Open-Meteo Air Quality API (CAMS/ECMWF Atmospheric Model)",
                    "pm2_5_ug_m3": pm25,
                    "pm10_ug_m3": pm10,
                    "no2_ug_m3": no2,
                    "so2_ug_m3": so2,
                    "o3_ug_m3": o3,
                    "co_ug_m3": co_ug,
                    "us_aqi_api": cur.get("us_aqi"),
                    "european_aqi_api": cur.get("european_aqi"),
                    "cpcb_naqi_estimated": cpcb_est,
                    "cpcb_category_estimated": classify_cpcb_aqi(cpcb_est),
                    "dominant_pollutant_est": dom,
                }
            )

        new_df = pd.DataFrame(records)
        if save_path.exists():
            prev_df = pd.read_csv(save_path)
            combined = pd.concat([prev_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["location_name", "api_timestamp_ist"], keep="last")
        else:
            combined = new_df

        combined.to_csv(save_path, index=False)
        logger.info("Fetched %d live Delhi AQ readings from Open-Meteo API.", len(records))
        return {"success": True, "records": records, "saved_path": str(save_path), "fetched_at_utc": fetched_utc}

    except Exception as exc:
        logger.warning("Live AQI API unavailable (%s). Historical pipeline remains unaffected.", exc)
        return {"success": False, "records": [], "error": str(exc), "saved_path": str(save_path)}


def load_live_readings(path: Path | str = LIVE_READINGS_PATH) -> pd.DataFrame:
    """Load saved live readings if available; otherwise return empty DataFrame."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)
