"""Machine Learning Model 3: Random Forest Regressor with strictly causal lag & calendar features."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import MODELS_DIR, get_logger

logger = get_logger(__name__)

LAG_STEPS = [1, 2, 3, 7, 14, 30]


def _make_single_feature_row(history: pd.Series, target_date: pd.Timestamp) -> dict[str, float]:
    """Compute strictly causal features for target_date using only history prior to target_date."""
    doy = target_date.dayofyear
    month = target_date.month
    dow = target_date.dayofweek
    vals = history.values
    n = len(vals)
    row: dict[str, float] = {}
    for lag in LAG_STEPS:
        row[f"lag_{lag}"] = float(vals[-lag]) if n >= lag else float(vals[0])

    win7 = vals[-7:] if n >= 7 else vals
    win30 = vals[-30:] if n >= 30 else vals
    row["roll_mean_7"] = float(np.mean(win7))
    row["roll_std_7"] = float(np.std(win7, ddof=1)) if len(win7) > 1 else 0.0
    row["roll_mean_30"] = float(np.mean(win30))
    row["roll_std_30"] = float(np.std(win30, ddof=1)) if len(win30) > 1 else 0.0
    row["diff_1_prev"] = float(vals[-1] - vals[-2]) if n >= 2 else 0.0
    row["month"] = float(month)
    row["dayofweek"] = float(dow)
    row["is_weekend"] = 1.0 if dow >= 5 else 0.0
    row["doy_sin"] = float(np.sin(2.0 * np.pi * doy / 365.25))
    row["doy_cos"] = float(np.cos(2.0 * np.pi * doy / 365.25))
    return row


def build_rf_features(aqi_series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build supervised feature matrix X and target y from a daily AQI series.
    All lag and rolling features use shifted historical values to prevent data leakage.
    """
    df = pd.DataFrame({"AQI": aqi_series.astype(float)})
    for lag in LAG_STEPS:
        df[f"lag_{lag}"] = df["AQI"].shift(lag)

    shifted = df["AQI"].shift(1)
    df["roll_mean_7"] = shifted.rolling(7).mean()
    df["roll_std_7"] = shifted.rolling(7).std()
    df["roll_mean_30"] = shifted.rolling(30).mean()
    df["roll_std_30"] = shifted.rolling(30).std()
    df["diff_1_prev"] = shifted.diff(1)

    idx = df.index
    df["month"] = idx.month.astype(float)
    df["dayofweek"] = idx.dayofweek.astype(float)
    df["is_weekend"] = (idx.dayofweek >= 5).astype(float)
    df["doy_sin"] = np.sin(2.0 * np.pi * idx.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * idx.dayofyear / 365.25)

    df = df.dropna()
    feature_cols = [c for c in df.columns if c != "AQI"]
    return df[feature_cols], df["AQI"]


def select_and_fit_rf(
    train_series: pd.Series,
    val_days: int = 180,
    param_grid: list[dict[str, Any]] | None = None,
    save_path: str | None = None,
) -> dict[str, Any]:
    """Tune Random Forest chronologically on train_series and fit final model."""
    if param_grid is None:
        param_grid = [
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 4},
            {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 3},
            {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 2},
            {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 4},
        ]

    X_all, y_all = build_rf_features(train_series)
    val_cutoff = train_series.index[-val_days]
    X_sub_tr = X_all[X_all.index < val_cutoff]
    y_sub_tr = y_all[y_all.index < val_cutoff]
    X_sub_val = X_all[X_all.index >= val_cutoff]
    y_sub_val = y_all[y_all.index >= val_cutoff]

    search_results: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_val_rmse = float("inf")

    for params in param_grid:
        rf = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
        rf.fit(X_sub_tr, y_sub_tr)
        preds = rf.predict(X_sub_val)
        val_rmse = float(np.sqrt(mean_squared_error(y_sub_val, preds)))
        val_mae = float(mean_absolute_error(y_sub_val, preds))
        search_results.append({**params, "val_mae": round(val_mae, 3), "val_rmse": round(val_rmse, 3)})
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_params = params

    assert best_params is not None
    final_rf = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params)
    final_rf.fit(X_all, y_all)

    if save_path is None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = str(MODELS_DIR / "rf_train_model.pkl")
    joblib.dump(final_rf, save_path, compress=("xz", 6))

    importances = dict(
        sorted(
            zip(X_all.columns, [round(float(v), 4) for v in final_rf.feature_importances_]),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    logger.info("Selected RandomForest %s (val RMSE=%.3f)", best_params, best_val_rmse)
    return {
        "best_params": best_params,
        "feature_columns": list(X_all.columns),
        "feature_importances": importances,
        "search_results": search_results,
        "fitted_model": final_rf,
        "model_path": save_path,
    }


def recursive_rf_forecast(
    model: RandomForestRegressor,
    history_series: pd.Series,
    horizon: int,
    feature_columns: list[str] | None = None,
) -> pd.Series:
    """
    Generate recursive multi-step forecasts without using any actual future AQI values.
    Predicted value at step t+k becomes lag_1 for step t+k+1.
    """
    hist = history_series.astype(float).copy()
    last_date = hist.index.max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    preds: list[float] = []

    for dt in future_dates:
        row = _make_single_feature_row(hist, dt)
        cols = feature_columns if feature_columns is not None else list(row.keys())
        X_step = pd.DataFrame([[row[c] for c in cols]], columns=cols)
        y_hat = float(np.clip(model.predict(X_step)[0], 0.0, 500.0))
        preds.append(round(y_hat, 1))
        hist.loc[dt] = y_hat

    return pd.Series(preds, index=future_dates, name="Predicted_AQI")
