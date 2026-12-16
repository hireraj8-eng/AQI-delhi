"""Unit and integration tests for the AQI analytics and ML forecasting package."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from aqi_ml import (
    aqi_category,
    build_feature_matrix,
    compute_epa_aqi_pm25,
    discover_patterns,
    forecast_future,
    generate_sample_aqi_data,
    load_aqi_data,
    train_and_compare_models,
)
from aqi_ml.cli import main as cli_main
from aqi_ml.models import TrainingBundle


class TestAQIPipeline(unittest.TestCase):
    def test_epa_aqi_pm25_breakpoints(self) -> None:
        self.assertEqual(compute_epa_aqi_pm25(0.0), 0.0)
        self.assertEqual(compute_epa_aqi_pm25(9.0), 50.0)
        self.assertEqual(compute_epa_aqi_pm25(35.4), 100.0)
        self.assertGreater(compute_epa_aqi_pm25(100.0), 150.0)
        self.assertEqual(aqi_category(42), "Good")
        self.assertEqual(aqi_category(125), "Unhealthy for Sensitive Groups")
        self.assertEqual(aqi_category(350), "Hazardous")

    def test_load_csv_aliases_and_missing_aqi_computation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "custom.csv"
            raw = pd.DataFrame(
                {
                    "datetime": pd.date_range("2026-01-01", periods=10, freq="1h"),
                    "PM2.5": [8.0, 12.0, np.nan, 28.0, 45.0, 60.0, 30.0, 18.0, 14.0, 10.0],
                    "ws": [3.0, 2.5, 2.0, 1.5, 1.0, 1.2, 2.4, 3.1, 3.5, 4.0],
                }
            )
            raw.to_csv(csv_path, index=False)
            loaded = load_aqi_data(csv_path)
            self.assertIn("timestamp", loaded.columns)
            self.assertIn("pm2_5", loaded.columns)
            self.assertIn("wind_speed", loaded.columns)
            self.assertIn("aqi", loaded.columns)
            self.assertFalse(loaded["aqi"].isna().any())

    def test_feature_matrix_no_nan_and_expected_columns(self) -> None:
        df = generate_sample_aqi_data(hours=200, seed=7)
        feat_df, cols = build_feature_matrix(df)
        self.assertGreater(len(feat_df), 150)
        self.assertIn("aqi_lag_1", cols)
        self.assertIn("aqi_roll_mean_24", cols)
        self.assertIn("stagnation_index_lag_1", cols)
        self.assertFalse(feat_df[cols].isna().any().any())

    def test_pattern_discovery_outputs_regimes_and_insights(self) -> None:
        df = generate_sample_aqi_data(hours=24 * 30, seed=11)
        patterns = discover_patterns(df, seed=11)
        self.assertIn("clustering", patterns)
        self.assertGreaterEqual(patterns["clustering"]["n_clusters"], 3)
        self.assertEqual(len(patterns["temporal_patterns"]["hourly_profile"]), 24)
        self.assertGreater(len(patterns["correlations"]), 0)
        self.assertGreater(len(patterns["pca"]["components"]), 0)
        self.assertGreater(len(patterns["insights"]), 3)

        # Ensure regimes are ordered by mean AQI ascending
        means = [r["mean_aqi"] for r in patterns["clustering"]["regimes"]]
        self.assertEqual(means, sorted(means))

    def test_train_save_load_and_forecast_future(self) -> None:
        df = generate_sample_aqi_data(hours=24 * 40, seed=21)
        bundle = train_and_compare_models(df, test_ratio=0.2, seed=21)
        self.assertIn(bundle.best_model_name, ("RidgeRegressor", "GradientBoostingRegressor"))
        self.assertGreater(bundle.comparison[bundle.best_model_name]["r2"], 0.4)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.json"
            bundle.save(model_path)
            loaded = TrainingBundle.load(model_path)
            fc = forecast_future(df, loaded, horizon=24)
            self.assertEqual(len(fc), 24)
            self.assertTrue((fc["predicted_aqi"] >= 0.0).all())
            self.assertTrue((fc["predicted_aqi"] <= 500.0).all())
            self.assertTrue((fc["lower_80"] <= fc["predicted_aqi"]).all())
            self.assertTrue((fc["upper_80"] >= fc["predicted_aqi"]).all())

    def test_cli_run_all_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            rc = cli_main(["run-all", "--hours", "360", "--horizon", "24", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            for fname in ("sample_aqi_data.csv", "patterns.json", "aqi_model.json", "forecast.csv", "aqi_report.html"):
                self.assertTrue((out_dir / fname).exists(), f"Missing {fname}")
            patterns_data = json.loads((out_dir / "patterns.json").read_text(encoding="utf-8"))
            self.assertEqual(patterns_data["summary"]["rows"], 360)


if __name__ == "__main__":
    unittest.main()
