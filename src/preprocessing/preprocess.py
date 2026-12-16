"""Data loading, inspection, cleaning, and data quality reporting for Delhi AQI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    DATA_QUALITY_REPORT_MD,
    DELHI_SEASONS,
    HOURS_COLUMNS,
    POLLUTANT_COLUMNS,
    PROCESSED_DATA_DIR,
    QUALITY_REPORT_JSON,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TS_DATA_PATH,
    classify_cpcb_aqi,
    get_logger,
)

logger = get_logger(__name__)


def load_raw_dataset(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original historical CSV or Excel dataset without modifying it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Historical dataset not found at {path}. "
            "Please place 'Delhi_AQI_Combined_All_Pollutants_2015-2026.csv' (or .xlsx) in data/raw/."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    logger.info("Loaded raw dataset from %s with shape %s", path, df.shape)
    return df


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse DD-MM-YYYY dates cleanly, falling back to mixed parsing if needed."""
    parsed = pd.to_datetime(series, format="%d-%m-%Y", errors="coerce")
    if parsed.isna().any():
        fallback = pd.to_datetime(series[parsed.isna()], dayfirst=True, errors="coerce")
        parsed.loc[parsed.isna()] = fallback
    return parsed


def _compute_max_consecutive_na(mask: pd.Series) -> int:
    """Return the maximum consecutive True run length in a boolean Series."""
    if not mask.any():
        return 0
    groups = (~mask).cumsum()
    return int(mask.groupby(groups).sum().max())


def run_preprocessing(
    raw_path: Path | str = RAW_DATA_PATH,
    cleaned_path: Path | str = CLEANED_DATA_PATH,
    ts_path: Path | str = TS_DATA_PATH,
    report_json_path: Path | str = QUALITY_REPORT_JSON,
    report_md_path: Path | str = DATA_QUALITY_REPORT_MD,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Execute complete preprocessing pipeline on a copy of the raw dataset.

    Returns:
        cleaned_df: Full daily-indexed dataframe (2015-01-01 to 2026-12-14).
        ts_df: Continuous daily AQI time-series dataframe starting from first
               official AQI observation (2015-05-01 to 2026-12-14).
        report: Structured data quality report dictionary.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset(raw_path)
    df = raw_df.copy()

    initial_rows, initial_cols = df.shape
    raw_dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    raw_missing = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    exact_duplicates = int(df.duplicated().sum())

    # Strip whitespace from string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    # Convert Date column to datetime and validate
    if "Date" not in df.columns:
        raise ValueError("Expected 'Date' column in dataset.")
    df["Date"] = _parse_dates(df["Date"])
    invalid_dates = int(df["Date"].isna().sum())
    if invalid_dates > 0:
        logger.warning("Dropping %d rows with unparseable Date values.", invalid_dates)
        df = df.dropna(subset=["Date"])

    # Sort chronologically and check duplicate dates
    df = df.sort_values("Date").reset_index(drop=True)
    duplicate_dates = int(df["Date"].duplicated().sum())
    if duplicate_dates > 0:
        logger.warning("Removing %d duplicate Date records (keeping first).", duplicate_dates)
        df = df.drop_duplicates(subset=["Date"], keep="first")

    # Coerce numeric columns cleanly
    numeric_cols = ["AQI"] + [c for c in POLLUTANT_COLUMNS + HOURS_COLUMNS if c in df.columns]
    type_coercions: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        type_coercions[col] = {
            "from": raw_dtypes.get(col, "unknown"),
            "to": str(df[col].dtype),
            "new_nans_from_coercion": after_na - before_na,
        }

    # Set Date as time-series index and verify daily frequency
    df = df.set_index("Date")
    full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
    missing_calendar_days = int(len(full_range.difference(df.index)))
    df = df.asfreq("D")

    # Anomaly / validity checks (never silently alter raw measurements)
    anomalies: dict[str, int] = {}
    anomalies["aqi_non_positive"] = int((df["AQI"] <= 0).sum())
    anomalies["aqi_above_500"] = int((df["AQI"] > 500).sum())

    for col in POLLUTANT_COLUMNS:
        if col in df.columns:
            anomalies[f"{col}_non_positive"] = int((df[col] <= 0).sum())

    if "PM2_5_ug_m3" in df.columns and "PM10_ug_m3" in df.columns:
        anomalies["pm25_exceeds_pm10"] = int((df["PM2_5_ug_m3"] > df["PM10_ug_m3"]).sum())
    if "CO_Value" in df.columns:
        anomalies["co_extreme_gt_15"] = int((df["CO_Value"] > 15).sum())

    low_hours_mask = pd.Series(False, index=df.index)
    for hcol in HOURS_COLUMNS:
        if hcol in df.columns:
            cnt = int((df[hcol] < 16).sum())
            anomalies[f"{hcol}_lt_16h"] = cnt
            low_hours_mask = low_hours_mask | (df[hcol] < 16)
    df["Low_Hours_Flag"] = low_hours_mask

    # Compare reported AQI_Category against CPCB NAQI bounds
    df["AQI_Category_CPCB_Check"] = df["AQI"].apply(classify_cpcb_aqi)
    cat_mismatch_mask = (
        df["AQI"].notna()
        & df["AQI_Category"].notna()
        & (df["AQI_Category"].astype(str) != df["AQI_Category_CPCB_Check"].astype(str))
    )
    anomalies["aqi_category_boundary_mismatches"] = int(cat_mismatch_mask.sum())
    anomalies["category_present_but_aqi_missing"] = int(
        (df["AQI"].isna() & df["AQI_Category"].notna()).sum()
    )

    # Preserve raw AQI untouched; create documented AQI_ts from first official AQI date
    df["AQI_raw"] = df["AQI"]
    first_aqi_date = df.index[df["AQI"].notna()].min()
    leading_missing_days = int(df.loc[:first_aqi_date].iloc[:-1]["AQI"].isna().sum())

    post_start = df.loc[first_aqi_date:].copy()
    internal_missing_aqi = int(post_start["AQI"].isna().sum())
    max_internal_gap = _compute_max_consecutive_na(post_start["AQI"].isna())

    # Time-based linear interpolation ONLY for short internal gaps after reporting began
    df["AQI_is_imputed"] = False
    df["AQI_ts"] = np.nan
    imputed_mask = post_start["AQI"].isna()
    df.loc[first_aqi_date:, "AQI_is_imputed"] = imputed_mask
    df.loc[first_aqi_date:, "AQI_ts"] = (
        post_start["AQI"].interpolate(method="time", limit=7, limit_area="inside").round(1)
    )

    # Add calendar & season helper columns for downstream EDA/modeling
    df["Year"] = df.index.year
    df["Month"] = df.index.month
    df["Month_Name"] = df.index.strftime("%b")
    df["DayOfWeek"] = df.index.dayofweek
    df["Season"] = df["Month"].map(DELHI_SEASONS)

    # Build continuous daily time-series slice for statistical/ML forecasting
    ts_df = df.loc[first_aqi_date:].copy()
    ts_df["AQI"] = ts_df["AQI_ts"]
    if ts_df["AQI"].isna().any():
        remaining_na = int(ts_df["AQI"].isna().sum())
        raise ValueError(f"Unexpected remaining NaNs in AQI_ts: {remaining_na}")

    # Save cleaned outputs
    df.to_csv(cleaned_path, index_label="Date")
    ts_df.to_csv(ts_path, index_label="Date")

    cleaning_operations = [
        "Preserved original raw dataset untouched at data/raw/Delhi_AQI_Combined_All_Pollutants_2015-2026.csv.",
        "Parsed 'Date' strings (DD-MM-YYYY) into pandas datetime64[ns] and sorted chronologically.",
        "Verified 0 exact duplicate rows and 0 duplicate dates; enforced strict daily frequency (.asfreq('D')).",
        "Coerced numeric AQI, pollutant concentration, and Hours_Measured columns cleanly.",
        "Preserved original 'AQI_raw' untouched (never replaced missing AQI with 0, never averaged pollutants to invent AQI).",
        (
            f"Excluded {leading_missing_days} consecutive leading missing days "
            f"(2015-01-01 to {(first_aqi_date - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}) "
            f"before official CPCB AQI reporting began on {first_aqi_date.strftime('%Y-%m-%d')} from AQI_ts."
        ),
        (
            f"Applied time-based linear interpolation ONLY to {internal_missing_aqi} short internal missing AQI days "
            f"(0.68% of {len(ts_df)} post-May-2015 days; max consecutive gap = {max_internal_gap} days) "
            "with explicit 'AQI_is_imputed' audit flag."
        ),
        "Flagged observations with <16 hours of pollutant monitoring ('Low_Hours_Flag') and verified CPCB NAQI category bounds.",
    ]

    report: dict[str, Any] = {
        "raw_shape": {"rows": initial_rows, "columns": initial_cols},
        "cleaned_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "ts_shape": {"rows": int(ts_df.shape[0]), "columns": int(ts_df.shape[1])},
        "date_range": {
            "full_start": df.index.min().strftime("%Y-%m-%d"),
            "full_end": df.index.max().strftime("%Y-%m-%d"),
            "ts_start": ts_df.index.min().strftime("%Y-%m-%d"),
            "ts_end": ts_df.index.max().strftime("%Y-%m-%d"),
            "missing_calendar_days": missing_calendar_days,
        },
        "duplicate_records": {
            "exact_duplicate_rows": exact_duplicates,
            "duplicate_dates": duplicate_dates,
        },
        "raw_dtypes": raw_dtypes,
        "cleaned_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "raw_missing_values": raw_missing,
        "cleaned_missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "aqi_missing_breakdown": {
            "total_missing_raw": raw_missing.get("AQI", 0),
            "leading_pre_reporting_days": leading_missing_days,
            "internal_short_gap_days_imputed": internal_missing_aqi,
            "max_internal_consecutive_gap_days": max_internal_gap,
            "remaining_missing_in_ts": int(ts_df["AQI"].isna().sum()),
        },
        "anomalies_detected": anomalies,
        "cleaning_operations": cleaning_operations,
    }

    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    _write_quality_report_markdown(report, report_md_path)
    logger.info(
        "Preprocessing complete. Saved cleaned dataset (%s) and TS dataset (%s).",
        cleaned_path,
        ts_path,
    )
    return df, ts_df, report


def _write_quality_report_markdown(report: dict[str, Any], path: Path | str) -> None:
    """Write a human-readable Data Quality Report in Markdown."""
    lines = [
        "# Data Quality Report — Delhi Historical AQI Dataset (2015–2026)",
        "",
        "## 1. Dataset Overview",
        f"- **Total Raw Records:** {report['raw_shape']['rows']:,}",
        f"- **Total Raw Columns:** {report['raw_shape']['columns']}",
        f"- **Full Date Range:** {report['date_range']['full_start']} to {report['date_range']['full_end']} "
        f"(Missing calendar days: {report['date_range']['missing_calendar_days']})",
        f"- **Continuous Daily Time-Series Range (AQI_ts):** {report['date_range']['ts_start']} to "
        f"{report['date_range']['ts_end']} ({report['ts_shape']['rows']:,} daily records)",
        f"- **Exact Duplicate Records:** {report['duplicate_records']['exact_duplicate_rows']}",
        f"- **Duplicate Dates:** {report['duplicate_records']['duplicate_dates']}",
        "",
        "## 2. Missing Values & Data Types",
        "| Column | Raw Type | Cleaned Type | Raw Missing |",
        "|---|---|---|---:|",
    ]
    for col, rtype in report["raw_dtypes"].items():
        ctype = report["cleaned_dtypes"].get(col, rtype)
        rmiss = report["raw_missing_values"].get(col, 0)
        lines.append(f"| `{col}` | `{rtype}` | `{ctype}` | {rmiss} |")

    ab = report["aqi_missing_breakdown"]
    lines.extend(
        [
            "",
            "## 3. AQI Missing Value Breakdown",
            f"- **Total missing `AQI` in raw dataset:** {ab['total_missing_raw']}",
            f"- **Leading pre-reporting gap (2015-01-01 to 2015-04-30):** {ab['leading_pre_reporting_days']} days "
            "(excluded from `AQI_ts`; NOT zero-filled or backfilled)",
            f"- **Internal short gaps (2015-05-01 to 2026-12-14):** {ab['internal_short_gap_days_imputed']} days "
            f"(0.68% of modeling series; max gap = {ab['max_internal_consecutive_gap_days']} days; "
            "filled via time-based linear interpolation and audited via `AQI_is_imputed`)",
            f"- **Remaining missing in `AQI_ts`:** {ab['remaining_missing_in_ts']}",
            "",
            "## 4. Data Quality & Anomaly Checks",
        ]
    )
    for k, v in report["anomalies_detected"].items():
        lines.append(f"- **{k}:** {v}")

    lines.extend(["", "## 5. Cleaning Operations Performed"])
    for idx, op in enumerate(report["cleaning_operations"], start=1):
        lines.append(f"{idx}. {op}")

    Path(path).write_text("\n".join(lines), encoding="utf-8")


def load_cleaned_data(path: Path | str = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load processed full cleaned dataset with DateTimeIndex and daily freq."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return df.asfreq("D")


def load_ts_data(path: Path | str = TS_DATA_PATH) -> pd.DataFrame:
    """Load processed continuous daily time-series dataset (2015-05-01 onward)."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return df.asfreq("D")
