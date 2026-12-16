"""Self-contained HTML + inline SVG visual report generator for AQI analytics & forecasting."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any
import pandas as pd

from .data_loader import aqi_category, aqi_color
from .models import TrainingBundle


def _svg_forecast_chart(recent_df: pd.DataFrame, forecast_df: pd.DataFrame) -> str:
    width, height = 860, 290
    pad_l, pad_r, pad_t, pad_b = 52, 24, 24, 38
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    hist = recent_df.tail(96).reset_index(drop=True)
    n_hist = len(hist)
    n_fut = len(forecast_df)
    total_pts = max(2, n_hist + n_fut)

    all_vals = list(hist["aqi"].astype(float)) + list(forecast_df["upper_80"].astype(float))
    y_max = max(120.0, max(all_vals) * 1.12)
    y_min = 0.0

    def sx(idx: int) -> float:
        return pad_l + (idx / max(1, total_pts - 1)) * plot_w

    def sy(val: float) -> float:
        ratio = (val - y_min) / max(1e-6, y_max - y_min)
        return pad_t + plot_h * (1.0 - ratio)

    # EPA reference lines
    ref_lines = []
    for level, label, color in ((50, "Good (50)", "#22c55e"), (100, "Moderate (100)", "#eab308"), (150, "Unhealthy (150)", "#ef4444")):
        if level <= y_max:
            y = sy(level)
            ref_lines.append(
                f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
                f'stroke="{color}" stroke-dasharray="4 4" stroke-opacity="0.45" stroke-width="1"/>'
                f'<text x="{pad_l + 4}" y="{y - 4:.1f}" fill="{color}" font-size="10" opacity="0.85">{label}</text>'
            )

    # Historical polyline
    hist_pts = " ".join(f"{sx(i):.1f},{sy(float(v)):.1f}" for i, v in enumerate(hist["aqi"]))

    # Forecast confidence band polygon (80%)
    band_upper = [(sx(n_hist - 1 + i + 1), sy(float(row["upper_80"]))) for i, (_, row) in enumerate(forecast_df.iterrows())]
    band_lower = [(sx(n_hist - 1 + i + 1), sy(float(row["lower_80"]))) for i, (_, row) in enumerate(forecast_df.iterrows())]
    if n_hist > 0:
        anchor = (sx(n_hist - 1), sy(float(hist["aqi"].iloc[-1])))
        band_pts = [anchor] + band_upper + list(reversed(band_lower)) + [anchor]
    else:
        band_pts = band_upper + list(reversed(band_lower))
    band_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in band_pts)

    # Forecast polyline anchored at last observed point
    fut_coords = []
    if n_hist > 0:
        fut_coords.append(f"{sx(n_hist - 1):.1f},{sy(float(hist['aqi'].iloc[-1])):.1f}")
    for i, (_, row) in enumerate(forecast_df.iterrows()):
        fut_coords.append(f"{sx(n_hist + i):.1f},{sy(float(row['predicted_aqi'])):.1f}")
    fut_pts = " ".join(fut_coords)

    split_x = sx(max(0, n_hist - 1))
    first_lbl = pd.Timestamp(hist["timestamp"].iloc[0]).strftime("%b %d %H:%M") if n_hist else ""
    split_lbl = pd.Timestamp(hist["timestamp"].iloc[-1]).strftime("%b %d %H:%M") if n_hist else "Now"
    end_lbl = pd.Timestamp(forecast_df["timestamp"].iloc[-1]).strftime("%b %d %H:%M") if n_fut else ""

    y_ticks = [0, round(y_max * 0.25), round(y_max * 0.5), round(y_max * 0.75), round(y_max)]
    y_grid = "".join(
        f'<text x="{pad_l - 8}" y="{sy(t) + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{t}</text>'
        for t in y_ticks
    )

    return f"""
    <svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Observed and Forecasted AQI">
      <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#0f172a" rx="6"/>
      {''.join(ref_lines)}
      <line x1="{split_x:.1f}" y1="{pad_t}" x2="{split_x:.1f}" y2="{pad_t + plot_h}" stroke="#38bdf8" stroke-dasharray="3 3" stroke-width="1.2"/>
      <polygon points="{band_str}" fill="#38bdf8" fill-opacity="0.18"/>
      <polyline fill="none" stroke="#94a3b8" stroke-width="2" points="{hist_pts}"/>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{fut_pts}"/>
      {y_grid}
      <text x="{pad_l}" y="{height - 10}" fill="#94a3b8" font-size="11">{html.escape(first_lbl)}</text>
      <text x="{split_x:.1f}" y="{height - 10}" text-anchor="middle" fill="#38bdf8" font-size="11">Forecast Start ({html.escape(split_lbl)})</text>
      <text x="{width - pad_r}" y="{height - 10}" text-anchor="end" fill="#94a3b8" font-size="11">{html.escape(end_lbl)}</text>
    </svg>
    """


def _svg_diurnal_chart(hourly_profile: list[dict[str, Any]]) -> str:
    width, height = 420, 240
    pad_l, pad_r, pad_t, pad_b = 44, 16, 20, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not hourly_profile:
        return "<p>No hourly data available.</p>"

    y_max = max(80.0, max(r["p90_aqi"] for r in hourly_profile) * 1.12)

    def sx(hour: int) -> float:
        return pad_l + (hour / 23.0) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h * (1.0 - val / max(1e-6, y_max))

    mean_pts = " ".join(f"{sx(r['hour']):.1f},{sy(r['mean_aqi']):.1f}" for r in hourly_profile)
    p90_pts = " ".join(f"{sx(r['hour']):.1f},{sy(r['p90_aqi']):.1f}" for r in hourly_profile)
    x_labels = "".join(
        f'<text x="{sx(h):.1f}" y="{height - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">{h:02d}h</text>'
        for h in (0, 6, 12, 18, 23)
    )
    y_labels = "".join(
        f'<text x="{pad_l - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{int(v)}</text>'
        for v in (0, round(y_max * 0.5), round(y_max))
    )

    return f"""
    <svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Hourly Diurnal AQI Pattern">
      <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#0f172a" rx="6"/>
      <polyline fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="4 3" points="{p90_pts}"/>
      <polyline fill="none" stroke="#22c55e" stroke-width="2.5" points="{mean_pts}"/>
      {x_labels}
      {y_labels}
    </svg>
    """


def _svg_bar_chart(items: list[tuple[str, float]], color: str = "#38bdf8", max_items: int = 8) -> str:
    subset = items[:max_items]
    if not subset:
        return "<p>No data available.</p>"
    width = 420
    row_h = 26
    pad_l, pad_r, pad_t = 148, 48, 12
    height = pad_t + row_h * len(subset) + 12
    bar_max_w = width - pad_l - pad_r
    max_val = max(1e-6, max(abs(v) for _, v in subset))

    bars = []
    for i, (name, val) in enumerate(subset):
        y = pad_t + i * row_h
        w = max(2.0, (abs(val) / max_val) * bar_max_w)
        fill = color if val >= 0 else "#f43f5e"
        bars.append(
            f'<text x="{pad_l - 8}" y="{y + 15}" text-anchor="end" fill="#cbd5e1" font-size="11">{html.escape(name)}</text>'
            f'<rect x="{pad_l}" y="{y + 4}" width="{w:.1f}" height="14" rx="3" fill="{fill}" opacity="0.88"/>'
            f'<text x="{pad_l + w + 6:.1f}" y="{y + 15}" fill="#94a3b8" font-size="11">{val:.3f}</text>'
        )

    return f'<svg viewBox="0 0 {width} {height}" class="chart-svg">{"".join(bars)}</svg>'


def generate_html_report(
    df: pd.DataFrame,
    patterns: dict[str, Any],
    bundle: TrainingBundle,
    forecast_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Render a complete standalone HTML report with interactive-styled SVG charts and tables."""
    summary = patterns["summary"]
    clustering = patterns["clustering"]
    best_metrics = bundle.comparison[bundle.best_model_name]

    peak_fut_row = forecast_df.loc[forecast_df["predicted_aqi"].idxmax()]
    mean_fut = float(forecast_df["predicted_aqi"].mean())

    insights_html = "".join(f"<li>{html.escape(ins)}</li>" for ins in patterns["insights"])

    model_rows = "".join(
        f"<tr class=\"{'highlight' if name == bundle.best_model_name else ''}\">"
        f"<td>{html.escape(name)}{' ★' if name == bundle.best_model_name else ''}</td>"
        f"<td>{m['mae']}</td><td>{m['rmse']}</td><td>{m['r2']}</td>"
        f"<td>{m['mape_pct']}%</td><td>{m['category_accuracy_pct']}%</td></tr>"
        for name, m in bundle.comparison.items()
    )

    regime_rows = "".join(
        f"<tr><td>{html.escape(r['label'])}</td><td>{r['share_pct']}% ({r['count']})</td>"
        f"<td><span class='badge' style='background:{aqi_color(r['mean_aqi'])}'>{r['mean_aqi']}</span></td>"
        f"<td>{r['centroid'].get('pm2_5', '—')}</td>"
        f"<td>{r['centroid'].get('no2', '—')}</td>"
        f"<td>{r['centroid'].get('o3', '—')}</td>"
        f"<td>{r['centroid'].get('wind_speed', '—')}</td></tr>"
        for r in clustering["regimes"]
    )

    episode_rows = "".join(
        f"<tr><td>{html.escape(ep['start'][:16].replace('T', ' '))}</td>"
        f"<td>{ep['duration_points']} steps</td>"
        f"<td><span class='badge' style='background:{aqi_color(ep['peak_aqi'])}'>{ep['peak_aqi']}</span></td>"
        f"<td>{html.escape(ep['category'])}</td>"
        f"<td>{ep.get('mean_wind_speed', '—')}</td></tr>"
        for ep in patterns["episodes"][:6]
    ) or "<tr><td colspan='5'>No severe spike episodes detected.</td></tr>"

    forecast_rows = "".join(
        f"<tr><td>+{int(r['step'])}</td>"
        f"<td>{pd.Timestamp(r['timestamp']).strftime('%Y-%m-%d %H:%M')}</td>"
        f"<td><strong>{r['predicted_aqi']}</strong></td>"
        f"<td>{r['lower_80']} – {r['upper_80']}</td>"
        f"<td><span class='badge' style='background:{aqi_color(r['predicted_aqi'])}'>{html.escape(r['category'])}</span></td></tr>"
        for _, r in forecast_df.head(24).iterrows()
    )

    fi_items = [(f["feature"], float(f["importance"])) for f in bundle.feature_importance]
    corr_items = [(c["feature"], float(c["pearson_r"])) for c in patterns["correlations"]]

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>AQI Analytics &amp; ML Forecast Report</title>
  <style>
    :root {{ --bg: #020617; --card: #0f172a; --border: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
    .container {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 56px; }}
    h1 {{ margin: 0 0 6px; font-size: 1.75rem; }}
    .subtitle {{ color: var(--muted); margin: 0 0 24px; font-size: 0.95rem; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 22px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
    .kpi .label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .value {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
    .kpi .sub {{ color: var(--muted); font-size: 0.82rem; margin-top: 2px; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
    .card h2 {{ margin: 0 0 12px; font-size: 1.1rem; color: #f8fafc; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    tr.highlight {{ background: rgba(56, 189, 248, 0.08); }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; color: #020617; font-weight: 700; font-size: 0.78rem; }}
    ul.insights {{ margin: 0; padding-left: 20px; }}
    ul.insights li {{ margin-bottom: 6px; }}
    .legend {{ font-size: 0.8rem; color: var(--muted); margin-top: 6px; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>AQI Data Analysis, Pattern Discovery &amp; ML Forecast</h1>
    <p class="subtitle">Window: {html.escape(summary['start'][:16].replace('T', ' '))} to {html.escape(summary['end'][:16].replace('T', ' '))} ({summary['rows']} observations) &middot; Selected Model: <strong>{html.escape(bundle.best_model_name)}</strong></p>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Historical Mean AQI</div>
        <div class="value">{summary['mean_aqi']}</div>
        <div class="sub">{html.escape(aqi_category(summary['mean_aqi']))} (Peak {summary['max_aqi']})</div>
      </div>
      <div class="kpi">
        <div class="label">Forecast Mean / Peak</div>
        <div class="value">{mean_fut:.1f} / {peak_fut_row['predicted_aqi']}</div>
        <div class="sub">Next {len(forecast_df)} steps ({html.escape(str(peak_fut_row['category']))})</div>
      </div>
      <div class="kpi">
        <div class="label">Model Accuracy (Test)</div>
        <div class="value">RMSE {best_metrics['rmse']}</div>
        <div class="sub">R² = {best_metrics['r2']} &middot; Tier Acc {best_metrics['category_accuracy_pct']}%</div>
      </div>
      <div class="kpi">
        <div class="label">ML Regimes (K-Means)</div>
        <div class="value">{clustering['n_clusters']} Regimes</div>
        <div class="sub">Silhouette = {clustering['silhouette_score']}</div>
      </div>
    </div>

    <div class="card">
      <h2>Observed History &amp; Future AQI Forecast (with 80% Confidence Band)</h2>
      {_svg_forecast_chart(df, forecast_df)}
      <div class="legend">Gray: Recent observed AQI &middot; Blue: {html.escape(bundle.best_model_name)} forecast &middot; Shaded blue: 80% prediction interval</div>
    </div>

    <div class="card">
      <h2>Discovered Key Insights</h2>
      <ul class="insights">{insights_html}</ul>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Diurnal 24-Hour Cycle (Mean vs. 90th Percentile)</h2>
        {_svg_diurnal_chart(patterns['temporal_patterns']['hourly_profile'])}
        <div class="legend">Green solid: Hourly mean AQI &middot; Amber dashed: 90th percentile AQI</div>
      </div>
      <div class="card">
        <h2>Top ML Forecast Feature Importances</h2>
        {_svg_bar_chart(fi_items, color="#38bdf8")}
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Pollutant &amp; Weather Correlations with AQI (Pearson r)</h2>
        {_svg_bar_chart(corr_items, color="#22c55e")}
        <div class="legend">Green: positive correlation with AQI &middot; Red: inverse correlation (dispersion)</div>
      </div>
      <div class="card">
        <h2>Model Benchmark (Chronological Test Split)</h2>
        <table>
          <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>MAPE</th><th>Tier Acc</th></tr></thead>
          <tbody>{model_rows}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Unsupervised K-Means Air-Quality Regimes</h2>
      <table>
        <thead><tr><th>Regime</th><th>Share</th><th>Mean AQI</th><th>PM2.5</th><th>NO2</th><th>O3</th><th>Wind</th></tr></thead>
        <tbody>{regime_rows}</tbody>
      </table>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Detected Anomaly / Spike Episodes</h2>
        <table>
          <thead><tr><th>Start</th><th>Duration</th><th>Peak AQI</th><th>Category</th><th>Wind</th></tr></thead>
          <tbody>{episode_rows}</tbody>
        </table>
      </div>
      <div class="card">
        <h2>Upcoming Forecast (First 24 Steps)</h2>
        <table>
          <thead><tr><th>Step</th><th>Timestamp</th><th>AQI</th><th>80% Band</th><th>Category</th></tr></thead>
          <tbody>{forecast_rows}</tbody>
        </table>
      </div>
    </div>
  </div>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    return out
