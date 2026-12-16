"""Unsupervised ML and statistical pattern discovery for AQI datasets."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
import pandas as pd

from .data_loader import aqi_category

CLUSTER_CANDIDATE_COLS = (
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
)


@dataclass
class ClusterRegime:
    cluster_id: int
    label: str
    count: int
    share_pct: float
    mean_aqi: float
    centroid: dict[str, float]


def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std, mean, std


def _kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=float)
    first_idx = int(rng.integers(0, n))
    centers[0] = X[first_idx]
    closest_sq = np.sum((X - centers[0]) ** 2, axis=1)

    for c in range(1, k):
        total = float(np.sum(closest_sq))
        if total <= 1e-12:
            centers[c] = X[int(rng.integers(0, n))]
            continue
        probs = closest_sq / total
        next_idx = int(rng.choice(n, p=probs))
        centers[c] = X[next_idx]
        dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, dist_sq)

    return centers


def fit_kmeans(
    X: np.ndarray,
    k: int,
    max_iter: int = 100,
    n_init: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit K-Means clustering using k-means++ initialization in pure NumPy."""
    rng = np.random.default_rng(seed)
    best_labels = np.zeros(X.shape[0], dtype=int)
    best_centers = np.zeros((k, X.shape[1]), dtype=float)
    best_inertia = float("inf")

    for _ in range(n_init):
        centers = _kmeans_plus_plus_init(X, k, rng)
        labels = np.zeros(X.shape[0], dtype=int)
        for _ in range(max_iter):
            dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            new_centers = centers.copy()
            for cid in range(k):
                mask = new_labels == cid
                if np.any(mask):
                    new_centers[cid] = np.mean(X[mask], axis=0)
                else:
                    new_centers[cid] = X[int(rng.integers(0, X.shape[0]))]
            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers

        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = centers

    return best_labels, best_centers, best_inertia


def silhouette_score(X: np.ndarray, labels: np.ndarray, max_samples: int = 800, seed: int = 42) -> float:
    """Compute approximate silhouette score (subsampled for large datasets)."""
    n = X.shape[0]
    unique = np.unique(labels)
    if len(unique) < 2 or n < 4:
        return 0.0

    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        X_sub = X[idx]
        labels_sub = labels[idx]
    else:
        X_sub = X
        labels_sub = labels

    m = X_sub.shape[0]
    diff = X_sub[:, None, :] - X_sub[None, :, :]
    dist_mat = np.sqrt(np.sum(diff ** 2, axis=2))

    scores = np.zeros(m, dtype=float)
    for i in range(m):
        own_mask = labels_sub == labels_sub[i]
        own_count = int(np.sum(own_mask))
        a_i = float(np.sum(dist_mat[i, own_mask]) / (own_count - 1)) if own_count > 1 else 0.0

        b_i = float("inf")
        for cid in unique:
            if cid == labels_sub[i]:
                continue
            other_mask = labels_sub == cid
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(dist_mat[i, other_mask])))
        if not np.isfinite(b_i):
            b_i = 0.0
        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0

    return float(np.mean(scores))


def _name_regime(rank: int, total: int, centroid: dict[str, float], global_means: dict[str, float]) -> str:
    aqi_val = centroid.get("aqi", 0.0)
    wind = centroid.get("wind_speed")
    wind_avg = global_means.get("wind_speed")
    no2 = centroid.get("no2")
    no2_avg = global_means.get("no2")
    o3 = centroid.get("o3")
    o3_avg = global_means.get("o3")

    if rank == 0 and aqi_val <= 60:
        suffix = "Breezy" if (wind is not None and wind_avg is not None and wind > wind_avg) else "Baseline"
        return f"Clean {suffix}"
    if rank == total - 1 and aqi_val >= 115:
        if wind is not None and wind_avg is not None and wind < wind_avg * 0.9:
            return "Stagnant Severe Episode"
        return "High Pollution Episode"
    if o3 is not None and o3_avg is not None and o3 > o3_avg * 1.15 and aqi_val < 120:
        return "Afternoon Photochemical / O3"
    if no2 is not None and no2_avg is not None and no2 > no2_avg * 1.12:
        return "Traffic & NO2 Peak"
    if aqi_val <= 75:
        return "Mild / Transitional"
    return "Elevated Particulate Haze"


def run_pca(X_std: np.ndarray, cols: list[str], n_components: int = 3) -> dict[str, Any]:
    """Compute PCA via SVD on standardized feature matrix."""
    n, p = X_std.shape
    k = min(n_components, p, n)
    _, singular_values, vt = np.linalg.svd(X_std, full_matrices=False)
    eigvals = (singular_values ** 2) / max(1, n - 1)
    total_var = float(np.sum(eigvals))
    ratios = eigvals[:k] / total_var if total_var > 1e-12 else np.zeros(k)

    components = []
    for idx in range(k):
        loadings = {col: round(float(vt[idx, j]), 4) for j, col in enumerate(cols)}
        top_drivers = sorted(loadings.items(), key=lambda item: abs(item[1]), reverse=True)[:4]
        components.append(
            {
                "component": f"PC{idx + 1}",
                "explained_variance_pct": round(float(ratios[idx] * 100.0), 2),
                "top_loadings": [{"feature": f, "loading": v} for f, v in top_drivers],
            }
        )

    return {
        "cumulative_variance_pct": round(float(np.sum(ratios) * 100.0), 2),
        "components": components,
    }


def detect_pollution_episodes(df: pd.DataFrame, z_threshold: float = 2.0, min_aqi: float = 95.0) -> list[dict[str, Any]]:
    """Detect contiguous anomalous AQI spike episodes using rolling z-score."""
    work = df.sort_values("timestamp").reset_index(drop=True)
    roll_mean = work["aqi"].rolling(window=48, min_periods=12, center=False).mean().bfill()
    roll_std = work["aqi"].rolling(window=48, min_periods=12, center=False).std().bfill().clip(lower=5.0)
    z = (work["aqi"] - roll_mean) / roll_std
    is_spike = (z >= z_threshold) & (work["aqi"] >= min_aqi)

    episodes: list[dict[str, Any]] = []
    in_ep = False
    start_idx = 0

    for i, flag in enumerate(is_spike.to_numpy()):
        if flag and not in_ep:
            in_ep = True
            start_idx = i
        elif not flag and in_ep:
            in_ep = False
            episodes.append(_summarize_episode(work.iloc[start_idx:i]))

    if in_ep:
        episodes.append(_summarize_episode(work.iloc[start_idx:]))

    episodes.sort(key=lambda ep: ep["peak_aqi"], reverse=True)
    return episodes[:10]


def _summarize_episode(seg: pd.DataFrame) -> dict[str, Any]:
    peak_row = seg.loc[seg["aqi"].idxmax()]
    summary: dict[str, Any] = {
        "start": pd.Timestamp(seg["timestamp"].iloc[0]).isoformat(),
        "end": pd.Timestamp(seg["timestamp"].iloc[-1]).isoformat(),
        "duration_points": int(len(seg)),
        "peak_aqi": round(float(seg["aqi"].max()), 1),
        "mean_aqi": round(float(seg["aqi"].mean()), 1),
        "category": aqi_category(float(seg["aqi"].max())),
    }
    if "wind_speed" in seg.columns:
        summary["mean_wind_speed"] = round(float(seg["wind_speed"].mean()), 2)
    if "pm2_5" in seg.columns:
        summary["peak_pm2_5"] = round(float(peak_row["pm2_5"]), 1)
    return summary


def discover_patterns(df: pd.DataFrame, k_range: tuple[int, int] = (3, 5), seed: int = 42) -> dict[str, Any]:
    """Run comprehensive statistical + unsupervised ML pattern discovery on AQI data."""
    work = df.sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(work["timestamp"])
    work["hour"] = ts.dt.hour
    work["dow"] = ts.dt.dayofweek
    work["day_name"] = ts.dt.day_name()
    work["month"] = ts.dt.strftime("%Y-%m")

    # 1. Summary statistics & category distribution
    cat_series = work["aqi"].apply(aqi_category)
    cat_counts = cat_series.value_counts().to_dict()
    total_rows = len(work)
    cat_distribution = {
        k: {"count": int(v), "pct": round(100.0 * v / total_rows, 2)}
        for k, v in cat_counts.items()
    }

    # Linear trend (AQI change per 30 days)
    elapsed_days = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(dtype=float) / 86400.0
    if np.std(elapsed_days) > 1e-6:
        slope_per_day = float(np.polyfit(elapsed_days, work["aqi"].to_numpy(dtype=float), 1)[0])
    else:
        slope_per_day = 0.0

    summary = {
        "rows": int(total_rows),
        "start": ts.iloc[0].isoformat(),
        "end": ts.iloc[-1].isoformat(),
        "mean_aqi": round(float(work["aqi"].mean()), 2),
        "median_aqi": round(float(work["aqi"].median()), 2),
        "std_aqi": round(float(work["aqi"].std()), 2),
        "min_aqi": round(float(work["aqi"].min()), 2),
        "max_aqi": round(float(work["aqi"].max()), 2),
        "p90_aqi": round(float(work["aqi"].quantile(0.90)), 2),
        "trend_per_30d": round(slope_per_day * 30.0, 2),
        "category_distribution": cat_distribution,
    }

    # 2. Temporal patterns (hourly diurnal, weekday/weekend, monthly)
    hourly_df = (
        work.groupby("hour")["aqi"]
        .agg(["mean", "median", lambda s: s.quantile(0.9)])
        .rename(columns={"<lambda_0>": "p90"})
        .reset_index()
    )
    hourly_profile = [
        {
            "hour": int(row["hour"]),
            "mean_aqi": round(float(row["mean"]), 2),
            "median_aqi": round(float(row["median"]), 2),
            "p90_aqi": round(float(row["p90"]), 2),
        }
        for _, row in hourly_df.iterrows()
    ]
    peak_hour = max(hourly_profile, key=lambda r: r["mean_aqi"])
    cleanest_hour = min(hourly_profile, key=lambda r: r["mean_aqi"])

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_means = work.groupby("day_name")["aqi"].mean().reindex(dow_order).dropna()
    dow_profile = [{"day": day, "mean_aqi": round(float(val), 2)} for day, val in dow_means.items()]

    weekday_mean = float(work.loc[work["dow"] < 5, "aqi"].mean()) if (work["dow"] < 5).any() else float(work["aqi"].mean())
    weekend_mean = float(work.loc[work["dow"] >= 5, "aqi"].mean()) if (work["dow"] >= 5).any() else float(work["aqi"].mean())

    monthly_means = work.groupby("month")["aqi"].mean()
    monthly_profile = [{"month": m, "mean_aqi": round(float(v), 2)} for m, v in monthly_means.items()]

    # 3. Feature correlations & lag autocorrelation
    num_cols = [c for c in CLUSTER_CANDIDATE_COLS if c in work.columns and c != "aqi"]
    correlations: list[dict[str, Any]] = []
    for col in num_cols:
        if work[col].std() > 1e-8 and work["aqi"].std() > 1e-8:
            corr = float(work["aqi"].corr(work[col]))
            if np.isfinite(corr):
                correlations.append({"feature": col, "pearson_r": round(corr, 4)})
    correlations.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

    autocorr = {}
    for lag in (1, 3, 6, 12, 24, 48):
        if len(work) > lag + 5:
            val = float(work["aqi"].autocorr(lag=lag))
            if np.isfinite(val):
                autocorr[f"lag_{lag}"] = round(val, 4)

    # 4. K-Means clustering for pollution regimes + PCA
    cluster_cols = [c for c in CLUSTER_CANDIDATE_COLS if c in work.columns and work[c].std() > 1e-8]
    X_raw = work[cluster_cols].to_numpy(dtype=float)
    X_std, mean_vec, std_vec = _standardize(X_raw)

    k_low, k_high = k_range
    k_high = min(k_high, max(2, len(work) // 10))
    k_low = min(k_low, k_high)

    best_k = k_low
    best_sil = -1.0
    best_labels = np.zeros(len(work), dtype=int)
    best_centers = np.zeros((k_low, len(cluster_cols)), dtype=float)

    for k in range(k_low, k_high + 1):
        labels, centers, _ = fit_kmeans(X_std, k=k, seed=seed)
        sil = silhouette_score(X_std, labels, seed=seed)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels
            best_centers = centers

    # Sort clusters by mean AQI ascending for consistent interpretation
    centers_orig = best_centers * std_vec + mean_vec
    aqi_idx = cluster_cols.index("aqi")
    order = np.argsort(centers_orig[:, aqi_idx])
    global_means = {col: float(work[col].mean()) for col in cluster_cols}

    regimes: list[dict[str, Any]] = []
    for rank, orig_cid in enumerate(order):
        mask = best_labels == orig_cid
        count = int(np.sum(mask))
        centroid = {col: round(float(centers_orig[orig_cid, j]), 2) for j, col in enumerate(cluster_cols)}
        label = _name_regime(rank, best_k, centroid, global_means)
        regime = ClusterRegime(
            cluster_id=rank,
            label=label,
            count=count,
            share_pct=round(100.0 * count / total_rows, 2),
            mean_aqi=round(float(work.loc[mask, "aqi"].mean()), 2) if count > 0 else centroid["aqi"],
            centroid=centroid,
        )
        regimes.append(asdict(regime))

    pca_result = run_pca(X_std, cluster_cols, n_components=3)
    episodes = detect_pollution_episodes(work)

    # 5. Human-readable key insights
    insights: list[str] = []
    insights.append(
        f"Average AQI is {summary['mean_aqi']} ({aqi_category(summary['mean_aqi'])}), "
        f"ranging from {summary['min_aqi']} to {summary['max_aqi']} across {total_rows} records."
    )
    insights.append(
        f"Diurnal cycle peaks around {peak_hour['hour']:02d}:00 (mean AQI {peak_hour['mean_aqi']}) "
        f"and is cleanest around {cleanest_hour['hour']:02d}:00 (mean AQI {cleanest_hour['mean_aqi']})."
    )
    diff_wk = weekday_mean - weekend_mean
    if abs(diff_wk) >= 1.5:
        direction = "higher" if diff_wk > 0 else "lower"
        insights.append(
            f"Weekday AQI ({weekday_mean:.1f}) averages {abs(diff_wk):.1f} points {direction} than weekend AQI ({weekend_mean:.1f})."
        )
    if correlations:
        top_corr = correlations[0]
        insights.append(
            f"Strongest driver correlated with AQI is '{top_corr['feature']}' (r = {top_corr['pearson_r']:+.3f})."
        )
    if "wind_speed" in work.columns:
        wind_corr = next((c for c in correlations if c["feature"] == "wind_speed"), None)
        if wind_corr and wind_corr["pearson_r"] < -0.15:
            insights.append(
                f"Wind dispersion effect detected: higher wind_speed lowers AQI (r = {wind_corr['pearson_r']:+.3f})."
            )
    if "lag_24" in autocorr:
        insights.append(
            f"Strong persistence and daily cycle: 1-step autocorr = {autocorr.get('lag_1', 0):.3f}, 24h autocorr = {autocorr['lag_24']:.3f}."
        )
    insights.append(
        f"K-Means discovered {best_k} distinct air-quality regimes (silhouette = {best_sil:.3f}); "
        f"largest regime is '{max(regimes, key=lambda r: r['count'])['label']}'."
    )

    return {
        "summary": summary,
        "temporal_patterns": {
            "hourly_profile": hourly_profile,
            "peak_hour": peak_hour,
            "cleanest_hour": cleanest_hour,
            "day_of_week_profile": dow_profile,
            "weekday_mean_aqi": round(weekday_mean, 2),
            "weekend_mean_aqi": round(weekend_mean, 2),
            "monthly_profile": monthly_profile,
        },
        "correlations": correlations,
        "autocorrelation": autocorr,
        "clustering": {
            "n_clusters": best_k,
            "silhouette_score": round(float(best_sil), 4),
            "features_used": cluster_cols,
            "regimes": regimes,
        },
        "pca": pca_result,
        "episodes": episodes,
        "insights": insights,
    }
