"""Statistical Time-Series Model 1: ARIMA(p, d, q)."""

from __future__ import annotations

import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

from src.config import MODELS_DIR, get_logger

logger = get_logger(__name__)


def select_and_fit_arima(
    train_series: pd.Series,
    val_days: int = 180,
    candidate_orders: list[tuple[int, int, int]] | None = None,
    save_path: str | None = None,
) -> dict[str, Any]:
    """
    Select optimal ARIMA(p, d, q) using chronological validation RMSE & AIC,
    then fit on full train_series.
    """
    if candidate_orders is None:
        candidate_orders = [
            (1, 0, 1),
            (2, 0, 1),
            (2, 0, 2),
            (3, 0, 2),
            (5, 0, 2),
            (1, 1, 1),
            (2, 1, 1),
            (2, 1, 2),
            (3, 1, 2),
            (5, 1, 2),
            (7, 1, 2),
        ]

    sub_train = train_series.iloc[:-val_days]
    sub_val = train_series.iloc[-val_days:]

    search_results: list[dict[str, Any]] = []
    best_order: tuple[int, int, int] | None = None
    best_val_rmse = float("inf")

    for order in candidate_orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_sub = ARIMA(sub_train, order=order).fit()
                applied = fit_sub.apply(train_series)
                val_pred = applied.fittedvalues.iloc[-val_days:]
            val_rmse = float(np.sqrt(mean_squared_error(sub_val, val_pred)))
            val_mae = float(mean_absolute_error(sub_val, val_pred))
            rec = {
                "order": list(order),
                "aic": round(float(fit_sub.aic), 2),
                "val_mae": round(val_mae, 3),
                "val_rmse": round(val_rmse, 3),
            }
            search_results.append(rec)
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_order = order
        except Exception as exc:
            logger.warning("ARIMA order %s failed: %s", order, exc)

    if best_order is None:
        best_order = (2, 1, 2)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_fit = ARIMA(train_series, order=best_order).fit()

    if save_path is None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = str(MODELS_DIR / "arima_train_model.pkl")
    joblib.dump(final_fit, save_path, compress=("xz", 6))

    logger.info("Selected ARIMA%s (val RMSE=%.3f, AIC=%.2f)", best_order, best_val_rmse, final_fit.aic)
    return {
        "best_order": best_order,
        "aic": round(float(final_fit.aic), 2),
        "bic": round(float(final_fit.bic), 2),
        "search_results": search_results,
        "fitted_model": final_fit,
        "model_path": save_path,
    }
