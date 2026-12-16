"""Statistical Time-Series Model 2: SARIMA(p, d, q)(P, D, Q, m)."""

from __future__ import annotations

import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import MODELS_DIR, get_logger

logger = get_logger(__name__)


def select_and_fit_sarima(
    train_series: pd.Series,
    val_days: int = 180,
    seasonal_period: int = 7,
    candidates: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]] | None = None,
    save_path: str | None = None,
) -> dict[str, Any]:
    """
    Select optimal SARIMA(p,d,q)(P,D,Q,m) with weekly period m=7
    using chronological validation RMSE, then fit on train_series.
    """
    if candidates is None:
        m = seasonal_period
        candidates = [
            ((1, 1, 1), (1, 0, 1, m)),
            ((2, 1, 2), (1, 0, 1, m)),
            ((2, 0, 1), (1, 0, 1, m)),
            ((2, 1, 1), (1, 1, 1, m)),
            ((3, 1, 2), (1, 0, 1, m)),
            ((2, 1, 2), (2, 0, 1, m)),
        ]

    sub_train = train_series.iloc[:-val_days]
    sub_val = train_series.iloc[-val_days:]

    search_results: list[dict[str, Any]] = []
    best_cfg: tuple[tuple[int, int, int], tuple[int, int, int, int]] | None = None
    best_val_rmse = float("inf")

    for order, seasonal_order in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_sub = SARIMAX(
                    sub_train,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=150)
                applied = fit_sub.apply(train_series)
                val_pred = applied.fittedvalues.iloc[-val_days:]
            val_rmse = float(np.sqrt(mean_squared_error(sub_val, val_pred)))
            val_mae = float(mean_absolute_error(sub_val, val_pred))
            rec = {
                "order": list(order),
                "seasonal_order": list(seasonal_order),
                "aic": round(float(fit_sub.aic), 2),
                "val_mae": round(val_mae, 3),
                "val_rmse": round(val_rmse, 3),
            }
            search_results.append(rec)
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_cfg = (order, seasonal_order)
        except Exception as exc:
            logger.warning("SARIMA %s x %s failed: %s", order, seasonal_order, exc)

    if best_cfg is None:
        best_cfg = ((2, 1, 2), (1, 0, 1, seasonal_period))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_fit = SARIMAX(
            train_series,
            order=best_cfg[0],
            seasonal_order=best_cfg[1],
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=200)

    if save_path is None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = str(MODELS_DIR / "sarima_train_model.pkl")
    joblib.dump(final_fit, save_path, compress=("xz", 6))

    logger.info(
        "Selected SARIMA%s x %s (val RMSE=%.3f, AIC=%.2f)",
        best_cfg[0],
        best_cfg[1],
        best_val_rmse,
        final_fit.aic,
    )
    return {
        "best_order": best_cfg[0],
        "best_seasonal_order": best_cfg[1],
        "aic": round(float(final_fit.aic), 2),
        "bic": round(float(final_fit.bic), 2),
        "search_results": search_results,
        "fitted_model": final_fit,
        "model_path": save_path,
    }
