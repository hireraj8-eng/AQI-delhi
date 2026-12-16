"""Supervised ML forecasting models, evaluation, serialization, and future forecasting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from .data_loader import aqi_category
from .features import EXOGENOUS_COLS, build_feature_matrix, infer_step_hours


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression and AQI-tier classification metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    err = y_t - y_p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    denom = np.maximum(np.abs(y_t), 1.0)
    mape = float(np.mean(np.abs(err) / denom) * 100.0)

    cat_matches = sum(aqi_category(t) == aqi_category(p) for t, p in zip(y_t, y_p))
    cat_acc = 100.0 * cat_matches / max(1, len(y_t))

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
        "category_accuracy_pct": round(cat_acc, 2),
    }


class RidgeRegressor:
    """L2-regularized linear regressor with internal feature standardization."""

    name = "RidgeRegressor"

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = float(alpha)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.mean_ = np.mean(X_arr, axis=0)
        self.std_ = np.where(np.std(X_arr, axis=0) < 1e-8, 1.0, np.std(X_arr, axis=0))
        Xs = (X_arr - self.mean_) / self.std_

        self.bias_ = float(np.mean(y_arr))
        yc = y_arr - self.bias_
        p = Xs.shape[1]
        gram = Xs.T @ Xs + self.alpha * np.eye(p)
        self.weights_ = np.linalg.solve(gram, Xs.T @ yc)

        abs_w = np.abs(self.weights_)
        total = float(np.sum(abs_w))
        self.feature_importances_ = abs_w / total if total > 1e-12 else np.zeros(p)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Model has not been fitted.")
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        return np.clip(self.bias_ + Xs @ self.weights_, 0.0, 500.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "ridge",
            "alpha": self.alpha,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "weights": self.weights_.tolist(),
            "bias": self.bias_,
            "feature_importances": self.feature_importances_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RidgeRegressor":
        model = cls(alpha=float(data["alpha"]))
        model.mean_ = np.asarray(data["mean"], dtype=float)
        model.std_ = np.asarray(data["std"], dtype=float)
        model.weights_ = np.asarray(data["weights"], dtype=float)
        model.bias_ = float(data["bias"])
        model.feature_importances_ = np.asarray(data["feature_importances"], dtype=float)
        return model


class _DecisionTreeRegressor:
    """Fast vectorized CART regression tree using exact sorted prefix-sum splits."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 10) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.tree_: dict[str, Any] = {}
        self.feature_gains_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, subsample_features: np.ndarray | None = None) -> "_DecisionTreeRegressor":
        n_features = X.shape[1]
        self.feature_gains_ = np.zeros(n_features, dtype=float)
        feat_indices = subsample_features if subsample_features is not None else np.arange(n_features)
        self.tree_ = self._build(X, y, depth=0, feat_indices=feat_indices)
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, feat_indices: np.ndarray) -> dict[str, Any]:
        n = len(y)
        node_val = float(np.mean(y))
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.std(y) < 1e-8:
            return {"leaf": True, "value": node_val}

        total_sum = float(np.sum(y))
        parent_score = (total_sum * total_sum) / n

        best_gain = 1e-9
        best_feat = -1
        best_thresh = 0.0

        left_cnt = np.arange(1, n, dtype=float)
        right_cnt = n - left_cnt
        valid_size = (left_cnt >= self.min_samples_leaf) & (right_cnt >= self.min_samples_leaf)

        for j in feat_indices:
            xj = X[:, j]
            order = np.argsort(xj, kind="mergesort")
            xs = xj[order]
            if xs[-1] - xs[0] < 1e-12:
                continue
            ys = y[order]
            left_sum = np.cumsum(ys)[:-1]
            right_sum = total_sum - left_sum

            # Only split between distinct feature values
            distinct = xs[:-1] != xs[1:]
            mask = valid_size & distinct
            if not np.any(mask):
                continue

            scores = np.where(
                mask,
                (left_sum * left_sum) / left_cnt + (right_sum * right_sum) / right_cnt,
                -np.inf,
            )
            idx = int(np.argmax(scores))
            gain = float(scores[idx] - parent_score)
            if gain > best_gain:
                best_gain = gain
                best_feat = int(j)
                best_thresh = float(0.5 * (xs[idx] + xs[idx + 1]))

        if best_feat == -1:
            return {"leaf": True, "value": node_val}

        assert self.feature_gains_ is not None
        self.feature_gains_[best_feat] += best_gain

        left_mask = X[:, best_feat] <= best_thresh
        return {
            "leaf": False,
            "feature": best_feat,
            "threshold": best_thresh,
            "left": self._build(X[left_mask], y[left_mask], depth + 1, feat_indices),
            "right": self._build(X[~left_mask], y[~left_mask], depth + 1, feat_indices),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=float)
        self._predict_node(self.tree_, X, np.arange(X.shape[0]), out)
        return out

    def _predict_node(self, node: dict[str, Any], X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if idx.size == 0:
            return
        if node["leaf"]:
            out[idx] = node["value"]
            return
        go_left = X[idx, node["feature"]] <= node["threshold"]
        self._predict_node(node["left"], X, idx[go_left], out)
        self._predict_node(node["right"], X, idx[~go_left], out)


class GradientBoostingRegressor:
    """Stochastic Gradient Boosted Regression Trees implemented in pure NumPy."""

    name = "GradientBoostingRegressor"

    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        min_samples_leaf: int = 12,
        subsample: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed
        self.init_pred_: float = 0.0
        self.trees_: list[dict[str, Any]] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressor":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        n, p = X_arr.shape
        rng = np.random.default_rng(self.seed)

        self.init_pred_ = float(np.mean(y_arr))
        pred = np.full(n, self.init_pred_, dtype=float)
        self.trees_ = []
        gains = np.zeros(p, dtype=float)

        sample_size = max(20, int(round(self.subsample * n))) if n > 30 else n

        for _ in range(self.n_estimators):
            residuals = y_arr - pred
            if sample_size < n:
                idx = rng.choice(n, size=sample_size, replace=False)
                X_sub, r_sub = X_arr[idx], residuals[idx]
            else:
                X_sub, r_sub = X_arr, residuals

            tree = _DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=min(self.min_samples_leaf, max(2, len(r_sub) // 6)),
            )
            tree.fit(X_sub, r_sub)
            update = tree.predict(X_arr)
            pred += self.learning_rate * update
            self.trees_.append(tree.tree_)
            if tree.feature_gains_ is not None:
                gains += tree.feature_gains_

        total_gain = float(np.sum(gains))
        self.feature_importances_ = gains / total_gain if total_gain > 1e-12 else np.zeros(p)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        pred = np.full(X_arr.shape[0], self.init_pred_, dtype=float)
        for tree_dict in self.trees_:
            step = np.empty(X_arr.shape[0], dtype=float)
            self._eval_tree(tree_dict, X_arr, np.arange(X_arr.shape[0]), step)
            pred += self.learning_rate * step
        return np.clip(pred, 0.0, 500.0)

    def _eval_tree(self, node: dict[str, Any], X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if idx.size == 0:
            return
        if node["leaf"]:
            out[idx] = node["value"]
            return
        go_left = X[idx, node["feature"]] <= node["threshold"]
        self._eval_tree(node["left"], X, idx[go_left], out)
        self._eval_tree(node["right"], X, idx[~go_left], out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "gbr",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "subsample": self.subsample,
            "seed": self.seed,
            "init_pred": self.init_pred_,
            "trees": self.trees_,
            "feature_importances": self.feature_importances_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientBoostingRegressor":
        model = cls(
            n_estimators=int(data["n_estimators"]),
            learning_rate=float(data["learning_rate"]),
            max_depth=int(data["max_depth"]),
            min_samples_leaf=int(data["min_samples_leaf"]),
            subsample=float(data["subsample"]),
            seed=int(data["seed"]),
        )
        model.init_pred_ = float(data["init_pred"])
        model.trees_ = list(data["trees"])
        model.feature_importances_ = np.asarray(data["feature_importances"], dtype=float)
        return model


@dataclass
class TrainingBundle:
    best_model_name: str
    model: RidgeRegressor | GradientBoostingRegressor
    feature_cols: list[str]
    residual_std: float
    step_hours: float
    comparison: dict[str, dict[str, float]]
    feature_importance: list[dict[str, Any]]
    test_preview: list[dict[str, Any]]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "best_model_name": self.best_model_name,
            "model": self.model.to_dict(),
            "feature_cols": self.feature_cols,
            "residual_std": self.residual_std,
            "step_hours": self.step_hours,
            "comparison": self.comparison,
            "feature_importance": self.feature_importance,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "TrainingBundle":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        m_dict = data["model"]
        if m_dict["type"] == "ridge":
            model: RidgeRegressor | GradientBoostingRegressor = RidgeRegressor.from_dict(m_dict)
        elif m_dict["type"] == "gbr":
            model = GradientBoostingRegressor.from_dict(m_dict)
        else:
            raise ValueError(f"Unknown model type: {m_dict['type']}")
        return cls(
            best_model_name=data["best_model_name"],
            model=model,
            feature_cols=list(data["feature_cols"]),
            residual_std=float(data["residual_std"]),
            step_hours=float(data["step_hours"]),
            comparison=data["comparison"],
            feature_importance=data["feature_importance"],
            test_preview=[],
        )


def train_and_compare_models(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> TrainingBundle:
    """Train Ridge and Gradient Boosting on a chronological split, evaluate, and refit winner."""
    feat_df, feature_cols = build_feature_matrix(df)
    if len(feat_df) < 40:
        raise ValueError(
            f"Not enough rows after lag feature generation ({len(feat_df)}). Provide at least ~65 records."
        )

    split_idx = int(round(len(feat_df) * (1.0 - test_ratio)))
    split_idx = max(25, min(split_idx, len(feat_df) - 10))

    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["aqi"].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df["aqi"].to_numpy(dtype=float)

    # Baseline: persistence (predict previous step's AQI)
    y_persist = test_df["aqi_lag_1"].to_numpy(dtype=float)
    persist_metrics = evaluate_predictions(y_test, y_persist)

    ridge = RidgeRegressor(alpha=8.0).fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    ridge_metrics = evaluate_predictions(y_test, ridge_pred)

    gbr = GradientBoostingRegressor(
        n_estimators=80,
        learning_rate=0.08,
        max_depth=4,
        min_samples_leaf=12,
        subsample=0.85,
        seed=seed,
    ).fit(X_train, y_train)
    gbr_pred = gbr.predict(X_test)
    gbr_metrics = evaluate_predictions(y_test, gbr_pred)

    comparison = {
        "PersistenceBaseline": persist_metrics,
        "RidgeRegressor": ridge_metrics,
        "GradientBoostingRegressor": gbr_metrics,
    }

    if gbr_metrics["rmse"] <= ridge_metrics["rmse"]:
        best_name = "GradientBoostingRegressor"
        best_test_pred = gbr_pred
        final_model: RidgeRegressor | GradientBoostingRegressor = GradientBoostingRegressor(
            n_estimators=80,
            learning_rate=0.08,
            max_depth=4,
            min_samples_leaf=12,
            subsample=0.85,
            seed=seed,
        )
    else:
        best_name = "RidgeRegressor"
        best_test_pred = ridge_pred
        final_model = RidgeRegressor(alpha=8.0)

    residual_std = float(np.std(y_test - best_test_pred))
    residual_std = max(residual_std, 2.5)

    # Refit selected model on all available feature rows for maximum forecast freshness
    X_all = feat_df[feature_cols].to_numpy(dtype=float)
    y_all = feat_df["aqi"].to_numpy(dtype=float)
    final_model.fit(X_all, y_all)

    importances = final_model.feature_importances_
    fi_list = [
        {"feature": col, "importance": round(float(imp), 4)}
        for col, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    ]

    preview_tail = test_df.tail(min(72, len(test_df)))
    preview_preds = best_test_pred[-len(preview_tail) :]
    test_preview = [
        {
            "timestamp": pd.Timestamp(ts).isoformat(),
            "actual_aqi": round(float(act), 1),
            "predicted_aqi": round(float(pred), 1),
        }
        for ts, act, pred in zip(preview_tail["timestamp"], preview_tail["aqi"], preview_preds)
    ]

    step_hours = infer_step_hours(pd.to_datetime(df["timestamp"]))
    return TrainingBundle(
        best_model_name=best_name,
        model=final_model,
        feature_cols=feature_cols,
        residual_std=round(residual_std, 3),
        step_hours=step_hours,
        comparison=comparison,
        feature_importance=fi_list,
        test_preview=test_preview,
    )


def _hourly_climatology(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[int, float]]:
    ts = pd.to_datetime(df["timestamp"])
    hours = ts.dt.hour
    clim: dict[str, dict[int, float]] = {}
    for col in cols:
        if col in df.columns:
            grouped = df.groupby(hours)[col].mean().to_dict()
            fallback = float(df[col].mean())
            clim[col] = {h: float(grouped.get(h, fallback)) for h in range(24)}
    return clim


def forecast_future(
    df: pd.DataFrame,
    bundle: TrainingBundle,
    horizon: int = 48,
) -> pd.DataFrame:
    """Autoregressively forecast `horizon` future steps with confidence intervals."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    work = df.sort_values("timestamp").reset_index(drop=True)
    ts_series = pd.to_datetime(work["timestamp"])
    step_hours = bundle.step_hours if bundle.step_hours > 0 else infer_step_hours(ts_series)
    last_ts = ts_series.iloc[-1]

    aqi_history = work["aqi"].to_numpy(dtype=float).tolist()
    present_exo = [c for c in EXOGENOUS_COLS if c in work.columns]
    clim = _hourly_climatology(work, present_exo)

    # Track last anomaly for damped diurnal persistence of exogenous drivers
    last_hour = int(last_ts.hour)
    last_anomalies = {
        col: float(work[col].iloc[-1]) - clim[col][last_hour] for col in present_exo
    }
    exo_state = {col: float(work[col].iloc[-1]) for col in present_exo}

    rows: list[dict[str, Any]] = []
    decay_tau = 12.0  # hours for weather/pollutant anomaly to revert toward diurnal normal

    for step in range(1, horizon + 1):
        fut_ts = last_ts + pd.Timedelta(hours=step_hours * step)
        hour = float(fut_ts.hour)
        dow = float(fut_ts.dayofweek)
        month = float(fut_ts.month)

        feat_map: dict[str, float] = {
            "hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
            "hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
            "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
            "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
            "month_sin": float(np.sin(2.0 * np.pi * (month - 1.0) / 12.0)),
            "month_cos": float(np.cos(2.0 * np.pi * (month - 1.0) / 12.0)),
            "is_weekend": 1.0 if dow >= 5.0 else 0.0,
        }

        for col in bundle.feature_cols:
            if col.startswith("aqi_lag_"):
                lag = int(col.split("_")[-1])
                feat_map[col] = float(aqi_history[-lag])

        recent_6 = np.asarray(aqi_history[-6:], dtype=float)
        recent_24 = np.asarray(aqi_history[-24:], dtype=float)
        feat_map["aqi_roll_mean_6"] = float(np.mean(recent_6))
        feat_map["aqi_roll_std_6"] = float(np.std(recent_6, ddof=1)) if len(recent_6) > 1 else 0.0
        feat_map["aqi_roll_mean_24"] = float(np.mean(recent_24))
        feat_map["aqi_roll_max_24"] = float(np.max(recent_24))
        feat_map["aqi_diff_1"] = float(aqi_history[-1] - aqi_history[-2])
        feat_map["aqi_diff_3"] = float(aqi_history[-1] - aqi_history[-4])

        # Exogenous lag_1 features use previous step's state
        for col in present_exo:
            feat_map[f"{col}_lag_1"] = exo_state[col]

        if "wind_speed" in exo_state and "humidity" in exo_state:
            feat_map["stagnation_index_lag_1"] = (exo_state["humidity"] / 100.0) / (
                exo_state["wind_speed"] + 0.5
            )

        x_vec = np.array([[feat_map[c] for c in bundle.feature_cols]], dtype=float)
        pred_aqi = float(bundle.model.predict(x_vec)[0])
        pred_aqi = float(np.clip(pred_aqi, 0.0, 500.0))

        # Uncertainty grows smoothly with forecast step
        horizon_scale = np.sqrt(1.0 + 0.14 * (step - 1))
        sigma_h = bundle.residual_std * horizon_scale
        lower_80 = float(np.clip(pred_aqi - 1.28 * sigma_h, 0.0, 500.0))
        upper_80 = float(np.clip(pred_aqi + 1.28 * sigma_h, 0.0, 500.0))
        lower_95 = float(np.clip(pred_aqi - 1.96 * sigma_h, 0.0, 500.0))
        upper_95 = float(np.clip(pred_aqi + 1.96 * sigma_h, 0.0, 500.0))

        rows.append(
            {
                "step": step,
                "timestamp": fut_ts,
                "predicted_aqi": round(pred_aqi, 1),
                "lower_80": round(lower_80, 1),
                "upper_80": round(upper_80, 1),
                "lower_95": round(lower_95, 1),
                "upper_95": round(upper_95, 1),
                "category": aqi_category(pred_aqi),
            }
        )

        # Update autoregressive histories for step + 1
        aqi_history.append(pred_aqi)
        elapsed_h = step * step_hours
        decay = float(np.exp(-elapsed_h / decay_tau))
        h_int = int(fut_ts.hour)
        for col in present_exo:
            next_val = clim[col][h_int] + decay * last_anomalies[col]
            if col != "temperature":
                next_val = max(0.0, next_val)
            exo_state[col] = next_val

    return pd.DataFrame(rows)
