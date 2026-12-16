"""Command-line interface for AQI data analysis, pattern discovery, and ML forecasting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .data_loader import generate_sample_aqi_data, load_aqi_data
from .models import TrainingBundle, forecast_future, train_and_compare_models
from .patterns import discover_patterns
from .report import generate_html_report


def _cmd_generate_data(args: argparse.Namespace) -> int:
    df = generate_sample_aqi_data(hours=args.hours, seed=args.seed, output_path=args.output)
    print(f"Generated {len(df)} hourly AQI records -> {args.output}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    df = load_aqi_data(args.data)
    patterns = discover_patterns(df, seed=args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(patterns, indent=2), encoding="utf-8")

    print(f"Pattern analysis complete ({len(df)} rows) -> {out}")
    for ins in patterns["insights"]:
        print(f"  - {ins}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    df = load_aqi_data(args.data)
    bundle = train_and_compare_models(df, test_ratio=args.test_ratio, seed=args.seed)
    saved = bundle.save(args.model_out)
    print(f"Trained & selected: {bundle.best_model_name} -> {saved}")
    for name, metrics in bundle.comparison.items():
        print(f"  {name}: MAE={metrics['mae']} RMSE={metrics['rmse']} R2={metrics['r2']} TierAcc={metrics['category_accuracy_pct']}%")
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    df = load_aqi_data(args.data)
    bundle = TrainingBundle.load(args.model)
    fc = forecast_future(df, bundle, horizon=args.horizon)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out, index=False)
    print(f"Forecasted {len(fc)} future steps using {bundle.best_model_name} -> {out}")
    print(fc.head(8).to_string(index=False))
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.data:
        df = load_aqi_data(args.data)
        data_source = str(args.data)
    else:
        sample_path = out_dir / "sample_aqi_data.csv"
        df = generate_sample_aqi_data(hours=args.hours, seed=args.seed, output_path=sample_path)
        data_source = str(sample_path)

    patterns = discover_patterns(df, seed=args.seed)
    patterns_path = out_dir / "patterns.json"
    patterns_path.write_text(json.dumps(patterns, indent=2), encoding="utf-8")

    bundle = train_and_compare_models(df, test_ratio=args.test_ratio, seed=args.seed)
    model_path = out_dir / "aqi_model.json"
    bundle.save(model_path)

    forecast_df = forecast_future(df, bundle, horizon=args.horizon)
    forecast_path = out_dir / "forecast.csv"
    forecast_df.to_csv(forecast_path, index=False)

    report_path = out_dir / "aqi_report.html"
    generate_html_report(df, patterns, bundle, forecast_df, report_path)

    print("=== AQI Analytics & ML Pipeline Complete ===")
    print(f"Data source : {data_source} ({len(df)} records)")
    print(f"Best model  : {bundle.best_model_name} (Test RMSE={bundle.comparison[bundle.best_model_name]['rmse']}, R2={bundle.comparison[bundle.best_model_name]['r2']})")
    print(f"Patterns    : {patterns_path}")
    print(f"Model file  : {model_path}")
    print(f"Forecast CSV: {forecast_path}")
    print(f"HTML Report : {report_path}")
    print("\nKey Discovered Patterns:")
    for ins in patterns["insights"]:
        print(f"  * {ins}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aqi-ml",
        description="Analyze AQI data, discover ML patterns, and forecast future AQI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-data", help="Generate realistic synthetic hourly AQI data.")
    p_gen.add_argument("--hours", type=int, default=24 * 120, help="Number of hourly records.")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--output", default="data/sample_aqi.csv")
    p_gen.set_defaults(func=_cmd_generate_data)

    p_ana = sub.add_parser("analyze", help="Run EDA, clustering, PCA, and spike pattern discovery.")
    p_ana.add_argument("--data", required=True, help="Path to input AQI CSV.")
    p_ana.add_argument("--seed", type=int, default=42)
    p_ana.add_argument("--output", default="outputs/patterns.json")
    p_ana.set_defaults(func=_cmd_analyze)

    p_tr = sub.add_parser("train", help="Train and benchmark ML forecasting models.")
    p_tr.add_argument("--data", required=True, help="Path to input AQI CSV.")
    p_tr.add_argument("--test-ratio", type=float, default=0.2)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--model-out", default="outputs/aqi_model.json")
    p_tr.set_defaults(func=_cmd_train)

    p_fc = sub.add_parser("forecast", help="Forecast future AQI steps from a saved model.")
    p_fc.add_argument("--data", required=True, help="Path to historical AQI CSV.")
    p_fc.add_argument("--model", required=True, help="Path to trained model JSON.")
    p_fc.add_argument("--horizon", type=int, default=48, help="Future steps to forecast.")
    p_fc.add_argument("--output", default="outputs/forecast.csv")
    p_fc.set_defaults(func=_cmd_forecast)

    p_all = sub.add_parser("run-all", help="Run end-to-end analysis, ML training, forecasting, and HTML report.")
    p_all.add_argument("--data", default=None, help="Optional CSV path. Generates synthetic data if omitted.")
    p_all.add_argument("--hours", type=int, default=24 * 120, help="Hours to generate if --data is omitted.")
    p_all.add_argument("--horizon", type=int, default=48, help="Future steps to forecast.")
    p_all.add_argument("--test-ratio", type=float, default=0.2)
    p_all.add_argument("--seed", type=int, default=42)
    p_all.add_argument("--out-dir", default="outputs")
    p_all.set_defaults(func=_cmd_run_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
