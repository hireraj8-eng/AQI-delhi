"""Streamlit Dashboard: Delhi Air Quality Index (AQI) Trend Analysis and Forecasting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLEANED_DATA_PATH,
    CPCB_AQI_CATEGORIES,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    POLLUTANT_COLUMNS,
    QUALITY_REPORT_JSON,
    REPORTS_DIR,
    TS_DATA_PATH,
)
from src.forecasting import forecast_future_aqi
from src.live_data import fetch_live_delhi_aqi, load_live_readings
from src.preprocessing import load_cleaned_data, load_ts_data

st.set_page_config(
    page_title="Delhi AQI Trend Analysis & Forecasting",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
    }
    .stAlert {border-radius: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_cleaned_df() -> pd.DataFrame:
    return load_cleaned_data(CLEANED_DATA_PATH)


@st.cache_data
def get_ts_df() -> pd.DataFrame:
    return load_ts_data(TS_DATA_PATH)


@st.cache_data
def get_json(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_test_predictions() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "test_predictions.csv", parse_dates=["Date"], index_col="Date")


def render_page_1_overview(df: pd.DataFrame, eda: dict, ts_summary: dict, meta: dict, quality: dict) -> None:
    st.title("Delhi Air Quality Index (AQI) Trend Analysis & Forecasting")
    st.caption("End-to-End Time Series Analysis & Machine Learning Project (2015–2026)")

    st.markdown(
        """
        ### Project Introduction
        Air pollution in Delhi is a critical public health and environmental challenge driven by winter temperature
        inversions, vehicular emissions, biomass/crop-residue burning, construction dust, and regional meteorology.
        This project analyzes **12 years of daily historical Delhi AQI and criteria pollutant records (2015–2026)**
        using **Statistical Time Series Models (ARIMA, SARIMA)** and **Machine Learning (Random Forest Regressor)**
        to uncover long-term trends, seasonal cycles, and generate 1-day, 3-day, and 7-day AQI forecasts.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Historical Days", f"{quality['raw_shape']['rows']:,}", "2015-01-01 to 2026-12-14")
    c2.metric("Observed Mean AQI", f"{eda['overall_observed_aqi']['mean']:.1f}", "CPCB Category: Poor")
    c3.metric("Peak Recorded AQI", f"{eda['overall_observed_aqi']['max']:.0f}", "Category: Severe")
    best_name = meta["best_model"]
    best_rmse = meta["models"][best_name]["test_metrics_1step"]["rmse"]
    c4.metric("Best Forecasting Model", best_name, f"Test RMSE: {best_rmse:.2f}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Project Objectives")
        st.markdown(
            """
            1. Audit, clean, and document the historical multi-pollutant Delhi dataset (`2015–2026`) without distorting missing AQI gaps.
            2. Conduct comprehensive Exploratory Data Analysis (EDA) across daily, monthly, yearly, and seasonal horizons using CPCB NAQI standards.
            3. Perform formal Time Series Analysis: Decomposition, ADF stationarity tests, ACF/PACF diagnostics, and rolling volatility.
            4. Build and chronologically evaluate **ARIMA**, **SARIMA**, and **Random Forest** models on an identical 365-day holdout year.
            5. Deliver multi-horizon (`1-day`, `3-day`, `7-day`) forecasts and an isolated optional **Live AQI Monitoring** module.
            """
        )

        st.subheader("Technologies Used")
        tech_df = pd.DataFrame(
            [
                ("Programming", "Python 3.14"),
                ("Data Processing", "Pandas, NumPy"),
                ("Visualization", "Matplotlib, Seaborn, Plotly"),
                ("Time Series & Stats", "Statsmodels (ADF, ACF/PACF, Decompose, ARIMA, SARIMA)"),
                ("Machine Learning", "Scikit-learn (RandomForestRegressor)"),
                ("Dashboard", "Streamlit"),
            ],
            columns=["Layer", "Technology"],
        )
        st.dataframe(tech_df, hide_index=True, width="stretch")

    with col_right:
        st.subheader("Dataset Information")
        st.markdown(
            f"""
            - **Primary Source File:** `Delhi_AQI_Combined_All_Pollutants_2015-2026.csv`
            - **Raw Dimensions:** {quality['raw_shape']['rows']:,} daily records × {quality['raw_shape']['columns']} columns
            - **Continuous Modeling Series (`AQI_ts`):** {quality['date_range']['ts_start']} to {quality['date_range']['ts_end']} ({quality['ts_shape']['rows']:,} days)
            - **Leading Pre-Reporting Exclusion:** {quality['aqi_missing_breakdown']['leading_pre_reporting_days']} days (Jan–Apr 2015 before official NAQI reporting began)
            - **Internal Short-Gap Imputation:** {quality['aqi_missing_breakdown']['internal_short_gap_days_imputed']} days (0.68%, max consecutive gap = {quality['aqi_missing_breakdown']['max_internal_consecutive_gap_days']} days)
            - **Pollutants Tracked:** PM2.5, PM10, O3, CO, SO2, NO2 (with daily measurement-hour counts)
            """
        )

        st.subheader("Key Project Findings")
        st.markdown(
            f"""
            - **Severe Winter & Post-Monsoon Spike:** November (`{eda['calendar_monthly_mean']['Nov']:.1f}`) and December (`{eda['calendar_monthly_mean']['Dec']:.1f}`) average >3× higher AQI than August (`{eda['calendar_monthly_mean']['Aug']:.1f}`).
            - **Particulate Matter Dominance:** PM10 (`r = {eda['aqi_correlations']['PM10_ug_m3']:.3f}`) and PM2.5 (`r = {eda['aqi_correlations']['PM2_5_ug_m3']:.3f}`) exhibit the strongest linear correlation with AQI.
            - **Only {eda['category_distribution']['Good']['pct']:.2f}% Good Days:** Out of {eda['overall_observed_aqi']['count']:,} observed days, only {eda['category_distribution']['Good']['count']} days met the CPCB *Good* (0–50) threshold.
            - **Stationarity & Persistence:** ADF rejects unit-root non-stationarity (`p = {ts_summary['adf_tests']['original']['p_value']:.6f}`), yet strong annual seasonality and lag-1 persistence (`ACF(1) = {ts_summary['acf_pacf_highlights']['orig_acf_lag1']:.3f}`) drive forecasting dynamics.
            - **Best Model:** **{best_name}** achieved the lowest 1-day-ahead Test RMSE (`{best_rmse:.2f}`) and strongest 7-day multi-step generalization (`RMSE = {meta['models'][best_name]['rolling_multistep_metrics']['7']['rmse']:.2f}`).
            """
        )


def render_page_2_historical(df: pd.DataFrame, eda: dict) -> None:
    st.title("Historical AQI Analysis (2015–2026)")
    obs = df[df["AQI_raw"].notna()].copy()

    min_d, max_d = obs.index.min().date(), obs.index.max().date()
    date_range = st.slider("Filter Date Range", min_value=min_d, max_value=max_d, value=(min_d, max_d))
    mask = (obs.index.date >= date_range[0]) & (obs.index.date <= date_range[1])
    sub = obs.loc[mask]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered Days", f"{len(sub):,}")
    c2.metric("Mean AQI", f"{sub['AQI_raw'].mean():.1f}")
    c3.metric("Median AQI", f"{sub['AQI_raw'].median():.1f}")
    c4.metric("Max AQI", f"{sub['AQI_raw'].max():.0f}")

    st.subheader("Daily AQI Trend with 30-Day Moving Average")
    fig_daily = go.Figure()
    fig_daily.add_trace(go.Scatter(x=sub.index, y=sub["AQI_raw"], mode="lines", name="Daily Observed AQI", line=dict(color="#4C78A8", width=1), opacity=0.45))
    roll30 = sub["AQI_raw"].rolling(30, min_periods=10).mean()
    fig_daily.add_trace(go.Scatter(x=sub.index, y=roll30, mode="lines", name="30-Day Rolling Mean", line=dict(color="#D62728", width=2.2)))
    fig_daily.update_layout(height=400, xaxis_title="Date", yaxis_title="AQI (CPCB NAQI)", hovermode="x unified")
    st.plotly_chart(fig_daily, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Monthly Average AQI (Calendar Cycle)")
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        m_df = pd.DataFrame(
            {"Month": month_order, "Mean_AQI": [eda["calendar_monthly_mean"][m] for m in month_order]}
        )
        fig_m = px.bar(m_df, x="Month", y="Mean_AQI", color="Mean_AQI", color_continuous_scale="YlOrRd", text_auto=".1f")
        fig_m.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig_m, width="stretch")

    with col2:
        st.subheader("Yearly Average AQI (2015*–2026)")
        y_df = pd.DataFrame(
            [{"Year": str(yr), "Mean_AQI": vals["mean"], "Median_AQI": vals["median"]} for yr, vals in eda["yearly_summary"].items()]
        )
        fig_y = go.Figure()
        fig_y.add_trace(go.Bar(x=y_df["Year"], y=y_df["Mean_AQI"], name="Mean AQI", marker_color="#4E79A7"))
        fig_y.add_trace(go.Scatter(x=y_df["Year"], y=y_df["Median_AQI"], name="Median AQI", mode="lines+markers", line=dict(color="#F28E2B", width=2.5)))
        fig_y.update_layout(height=380, xaxis_title="Year (*2015 from May 1)", yaxis_title="AQI")
        st.plotly_chart(fig_y, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("AQI Category Distribution (CPCB Standard)")
        cat_rows = []
        for c in CPCB_AQI_CATEGORIES:
            name = c["category"]
            info = eda["category_distribution"].get(name, {"count": 0, "pct": 0.0})
            cat_rows.append({"Category": name, "Range": f"{c['min']}–{c['max']}", "Days": info["count"], "Share (%)": info["pct"], "Color": c["color"]})
        cat_df = pd.DataFrame(cat_rows)
        fig_cat = px.bar(cat_df, x="Category", y="Days", color="Category", color_discrete_map={r["Category"]: r["Color"] for r in cat_rows}, text="Share (%)")
        fig_cat.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_cat.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig_cat, width="stretch")

    with col4:
        st.subheader("Highest & Lowest AQI Periods")
        t1, t2 = st.tabs(["Worst Months & Days", "Cleanest Months & Days"])
        with t1:
            st.markdown("**Top 5 Most Polluted Months**")
            st.dataframe(pd.DataFrame(eda["worst_months"]), hide_index=True, width="stretch")
            st.markdown("**Top 5 Worst Days**")
            st.dataframe(pd.DataFrame(eda["top_worst_days"][:5]), hide_index=True, width="stretch")
        with t2:
            st.markdown("**Top 5 Cleanest Months**")
            st.dataframe(pd.DataFrame(eda["best_months"]), hide_index=True, width="stretch")
            st.markdown("**Top 5 Cleanest Days**")
            st.dataframe(pd.DataFrame(eda["top_best_days"][:5]), hide_index=True, width="stretch")


def render_page_3_pollutants(df: pd.DataFrame) -> None:
    st.title("Pollutant Analysis")
    avail = [c for c in POLLUTANT_COLUMNS if c in df.columns]
    if not avail:
        st.warning("No recognized pollutant columns found in the dataset.")
        return

    st.info(f"Detected pollutant columns in dataset: {', '.join(avail)}")

    col1, col2 = st.columns(2)
    if "PM2_5_ug_m3" in avail:
        with col1:
            st.subheader("PM2.5 Daily & 30-Day Trend (µg/m³)")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.index, y=df["PM2_5_ug_m3"], name="Daily PM2.5", opacity=0.35, line=dict(color="#9467BD", width=1)))
            fig.add_trace(go.Scatter(x=df.index, y=df["PM2_5_ug_m3"].rolling(30, min_periods=10).mean(), name="30-Day Mean", line=dict(color="#4B0082", width=2)))
            fig.add_hline(y=60, line_dash="dash", line_color="green", annotation_text="CPCB 24h NAAQS (60)")
            fig.update_layout(height=380, yaxis_title="µg/m³")
            st.plotly_chart(fig, width="stretch")

    if "PM10_ug_m3" in avail:
        with col2:
            st.subheader("PM10 Daily & 30-Day Trend (µg/m³)")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.index, y=df["PM10_ug_m3"], name="Daily PM10", opacity=0.35, line=dict(color="#8C564B", width=1)))
            fig.add_trace(go.Scatter(x=df.index, y=df["PM10_ug_m3"].rolling(30, min_periods=10).mean(), name="30-Day Mean", line=dict(color="#5C2E00", width=2)))
            fig.add_hline(y=100, line_dash="dash", line_color="green", annotation_text="CPCB 24h NAAQS (100)")
            fig.update_layout(height=380, yaxis_title="µg/m³")
            st.plotly_chart(fig, width="stretch")

    st.subheader("Monthly Pollutant Comparison")
    selected_polls = st.multiselect("Select pollutants to compare across calendar months", avail, default=avail[:4])
    if selected_polls:
        month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        m_means = df.groupby("Month")[selected_polls].mean()
        norm = st.checkbox("Normalize each pollutant by its peak monthly mean (0–1 scale)", value=True)
        plot_df = (m_means / m_means.max()) if norm else m_means
        plot_df.index = month_labels
        fig_comp = px.line(plot_df, markers=True, labels={"index": "Month", "value": "Normalized Level" if norm else "Mean Concentration"})
        fig_comp.update_layout(height=400)
        st.plotly_chart(fig_comp, width="stretch")

    st.subheader("Correlation Matrix (AQI vs Available Pollutants)")
    corr_cols = ["AQI_raw"] + avail
    corr = df[corr_cols].corr().round(3)
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig_corr.update_layout(height=460)
    st.plotly_chart(fig_corr, width="stretch")


def render_page_4_timeseries(ts_summary: dict) -> None:
    st.title("Time Series Analysis")
    st.markdown(
        """
        Understanding **Trend**, **Seasonality**, and **Randomness (Residuals)** is essential before fitting
        statistical time-series models. All analyses below are computed on `AQI_ts`
        (`2015-05-01` to `2026-12-14`, 4,246 continuous daily records).
        """
    )

    st.subheader("A. Stationarity Testing — Augmented Dickey-Fuller (ADF) Test")
    st.markdown("**Null Hypothesis ($H_0$):** The time series has a unit root (is non-stationary). Rejecting $H_0$ at $p < 0.05$ supports stationarity.")
    adf_rows = []
    for key in ["original", "first_difference", "seasonal_7d_difference"]:
        t = ts_summary["adf_tests"][key]
        adf_rows.append(
            {
                "Series": t["series_name"],
                "ADF Statistic": t["adf_statistic"],
                "p-value": t["p_value"],
                "Lags Used": t["lags_used"],
                "1% Critical": t["critical_values"]["1%"],
                "5% Critical": t["critical_values"]["5%"],
                "Result": t["interpretation"],
            }
        )
    st.dataframe(pd.DataFrame(adf_rows), hide_index=True, width="stretch")
    st.info(
        "Although the ADF test rejects a unit root on the raw series (mean-reverting annual cycle), "
        "strong seasonal swings and slow ACF decay (lag-30 ACF = 0.532) mean differencing (`d=1`) "
        "stabilizes short-term persistence and eliminates residual drift in ARIMA/SARIMA."
    )

    st.subheader("B. Rolling Statistics (30-Day & 365-Day Mean and Volatility)")
    st.image(str(FIGURES_DIR / "09_rolling_statistics.png"), width="stretch")

    st.subheader("C. Seasonal Decomposition (Trend, Seasonality, Residuals)")
    tab_d, tab_m = st.tabs(["Daily Series (Period = 365 Days)", "Monthly Mean Series (Period = 12 Months)"])
    with tab_d:
        st.image(str(FIGURES_DIR / "10_ts_decomposition_daily.png"), width="stretch")
        dvar = ts_summary["decomposition_daily_365"]
        st.caption(
            f"Variance shares (Daily): Seasonal = {dvar['seasonal_variance']:.1f}, "
            f"Residual = {dvar['residual_variance']:.1f}, Trend = {dvar['trend_variance']:.1f} "
            f"(Seasonal amplitude: {dvar['seasonal_amplitude_min']:.1f} to +{dvar['seasonal_amplitude_max']:.1f} AQI)."
        )
    with tab_m:
        st.image(str(FIGURES_DIR / "11_ts_decomposition_monthly.png"), width="stretch")

    st.subheader("D. Autocorrelation (ACF) & Partial Autocorrelation (PACF)")
    st.image(str(FIGURES_DIR / "12_acf_pacf_plots.png"), width="stretch")
    st.markdown(
        """
        - **ACF (Original):** Decays gradually (`lag 1 = 0.898`, `lag 7 = 0.725`, `lag 30 = 0.532`), confirming strong day-to-day persistence and seasonality.
        - **PACF (Original):** Sharp spike at `lag 1 (0.898)` with smaller contributions at `lag 2 (0.095)` and `lag 7 (0.076)`, indicating low-order AR terms plus a weekly lag.
        - **Differenced (d=1) ACF/PACF:** Significant negative lag-1 spike (`-0.141`) guides MA(`q=1,2`) and AR(`p=2`) selection.
        """
    )


def render_page_5_forecasting(ts_df: pd.DataFrame, meta: dict) -> None:
    st.title("Future AQI Forecasting")
    st.warning(
        "Forecasts below are statistical/ML projections beyond the last historical observation "
        f"({ts_df.index.max().strftime('%Y-%m-%d')}). They must NOT be interpreted as actual measured CPCB readings."
    )

    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        model_choice = st.selectbox("Select Forecasting Model", ["Random Forest", "SARIMA", "ARIMA"], index=0)
    with col_ctrl2:
        horizon = st.radio("Forecast Horizon", [1, 3, 7], index=2, horizontal=True, format_func=lambda x: f"{x}-Day Forecast")

    fc_df = forecast_future_aqi(model_choice, horizon=horizon)

    st.subheader(f"{horizon}-Day AQI Forecast Using {model_choice}")
    recent = ts_df["AQI"].tail(45)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.index, y=recent.values, mode="lines+markers", name="Recent Historical AQI (Actual/TS)", line=dict(color="#1F77B4", width=2)))
    fig.add_trace(go.Scatter(x=fc_df["Forecast_Date"], y=fc_df["Predicted_AQI"], mode="lines+markers", name=f"Predicted AQI ({model_choice})", line=dict(color="#D62728", width=2.8, dash="dash"), marker=dict(size=8)))

    if fc_df["Upper_95_CI"].notna().all():
        fig.add_trace(
            go.Scatter(
                x=list(fc_df["Forecast_Date"]) + list(fc_df["Forecast_Date"][::-1]),
                y=list(fc_df["Upper_95_CI"]) + list(fc_df["Lower_95_CI"][::-1]),
                fill="toself",
                fillcolor="rgba(214, 39, 40, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Uncertainty Interval",
            )
        )
    fig.update_layout(height=430, xaxis_title="Date", yaxis_title="AQI (CPCB NAQI)", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Forecast Prediction Table")
    display_fc = fc_df[["Forecast_Date", "Model_Used", "Predicted_AQI", "Predicted_Category", "Lower_95_CI", "Upper_95_CI"]].copy()
    display_fc["Forecast_Date"] = pd.to_datetime(display_fc["Forecast_Date"]).dt.strftime("%Y-%m-%d")
    st.dataframe(display_fc, hide_index=True, width="stretch")

    st.subheader("Recent Test-Set Validation: Actual vs Predicted (2025-12-15 to 2026-12-14)")
    test_df = get_test_predictions()
    col_map = {"ARIMA": "ARIMA_Pred", "SARIMA": "SARIMA_Pred", "Random Forest": "RandomForest_Pred"}
    pred_col = col_map[model_choice]
    fig_val = go.Figure()
    fig_val.add_trace(go.Scatter(x=test_df.index, y=test_df["Actual_AQI"], name="Actual AQI", line=dict(color="#111111", width=1.8)))
    fig_val.add_trace(go.Scatter(x=test_df.index, y=test_df[pred_col], name=f"{model_choice} (1-Step Test Pred)", line=dict(color="#E15759", width=1.4)))
    fig_val.update_layout(height=360, xaxis_title="Test Date", yaxis_title="AQI", hovermode="x unified")
    st.plotly_chart(fig_val, width="stretch")


def render_page_6_comparison(meta: dict) -> None:
    st.title("Model Comparison & Evaluation")
    st.markdown(
        f"**Chronological Evaluation Period:** `{meta['split']['test_start']}` to `{meta['split']['test_end']}` "
        f"({meta['split']['test_days']} days) | **Training Period:** `{meta['split']['train_start']}` to `{meta['split']['train_end']}` "
        f"({meta['split']['train_days']:,} days)"
    )

    best_model = meta["best_model"]
    st.success(
        f"**Best-Performing Model (Data-Driven Selection):** `{best_model}` — "
        f"Test RMSE = `{meta['models'][best_model]['test_metrics_1step']['rmse']:.3f}`, "
        f"MAE = `{meta['models'][best_model]['test_metrics_1step']['mae']:.3f}`, "
        f"R² = `{meta['models'][best_model]['test_metrics_1step']['r2']:.4f}`"
    )

    rows = []
    for name in ["ARIMA", "SARIMA", "Random Forest"]:
        m = meta["models"][name]
        m1 = m["test_metrics_1step"]
        mm = m["rolling_multistep_metrics"]
        cfg = (
            f"ARIMA{tuple(m['order'])}"
            if name == "ARIMA"
            else (
                f"SARIMA{tuple(m['order'])}x{tuple(m['seasonal_order'])}"
                if name == "SARIMA"
                else f"RF(trees={m['best_params']['n_estimators']}, min_leaf={m['best_params']['min_samples_leaf']})"
            )
        )
        rows.append(
            {
                "Model": name,
                "Category": m["model_type"],
                "Configuration": cfg,
                "1-Step MAE": m1["mae"],
                "1-Step RMSE": m1["rmse"],
                "1-Step R²": m1["r2"],
                "3-Day Rolling RMSE": mm["3"]["rmse"],
                "7-Day Rolling RMSE": mm["7"]["rmse"],
                "7-Day Rolling R²": mm["7"]["r2"],
            }
        )
    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, hide_index=True, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.image(str(FIGURES_DIR / "14_model_comparison_metrics.png"), width="stretch")
    with col2:
        st.image(str(FIGURES_DIR / "15_rf_feature_importance.png"), width="stretch")

    st.subheader("Test Set Actual vs Predicted Overlay (All Three Models)")
    st.image(str(FIGURES_DIR / "13_model_test_predictions.png"), width="stretch")

    st.subheader("Model Limitations & Forecasting Uncertainty")
    st.markdown(
        """
        - **Unobserved Exogenous Shocks:** Purely historical AQI models do not observe sudden meteorological shifts (wind speed, mixing height, rainfall), crop-burning spikes, or policy interventions (GRAP restrictions, Diwali firecrackers).
        - **Error Growth Over Horizon:** As shown in the 1-day vs 7-day rolling evaluation, RMSE widens from ~`39–40` (1-day) to ~`65–68` (7-day) as forecast uncertainty compounds recursively.
        - **SARIMA Period Tradeoff:** Daily SARIMA uses `m = 7` (weekly human-activity cycle); modeling `m = 365` directly in state-space SARIMAX is computationally intractable, whereas Random Forest captures annual seasonality via cyclical day-of-year (`sin`/`cos`) and month features.
        """
    )


def render_page_7_about() -> None:
    st.title("About the Project")
    st.markdown(
        """
        ### Title
        **Delhi Air Quality Index (AQI) Trend Analysis and Forecasting Using Time Series and Machine Learning**

        ### Problem Statement
        Delhi regularly experiences hazardous air pollution episodes, especially during post-monsoon and winter months.
        Reliable short-term (`1–7 day`) AQI forecasting and empirical trend decomposition are vital for public health
        advisories, traffic/construction planning, and environmental policy evaluation.

        ### Methodology
        1. **Raw Data Preservation & Preprocessing:** Audited 4,366 daily records (`2015-01-01` to `2026-12-14`), preserved raw values untouched, excluded 120 pre-reporting leading missing days (`Jan–Apr 2015`), and interpolated only 29 short internal gaps (`<= 5` days) with audit flags.
        2. **Exploratory Data Analysis (EDA):** Evaluated daily, monthly, yearly, and seasonal patterns under CPCB India NAQI thresholds plus pollutant correlations.
        3. **Statistical Time Series Analysis:** Ran ADF stationarity tests, additive seasonal decomposition (`period=365` & `12`), ACF/PACF diagnostics, and rolling mean/volatility tracking.
        4. **Forecasting Models:** Compared two statistical time-series models (**ARIMA**, **SARIMA**) and one machine learning model (**Random Forest Regressor** with strictly causal lags & cyclical calendar features).
        5. **Chronological Validation:** Evaluated all three models on the exact same 365-day holdout period (`2025-12-15` to `2026-12-14`) without random shuffling or data leakage.
        6. **Optional Live Monitoring:** Isolated live API collector (`Open-Meteo Air Quality API`) storing recent readings separately from historical records.

        ### Limitations & Future Scope
        - Incorporate real-time meteorological variables (wind speed, boundary-layer height, temperature, relative humidity, rainfall) as exogenous features (SARIMAX / Gradient Boosting).
        - Integrate authenticated station-level CPCB CAAQMS sensor feeds across all 40+ Delhi monitoring stations when institutional API credentials are available.
        - Add probabilistic conformal prediction intervals for extreme Severe-category (>400 AQI) events.
        """
    )


def render_page_live_monitoring() -> None:
    st.title("Live AQI Monitoring (Optional Separate Module)")
    st.info(
        "Live observations are stored separately in `data/live/live_aqi_readings.csv` and are NEVER mixed "
        "into the historical dataset. Historical analysis and forecasting always remain 100% independent of API availability."
    )

    if st.button("Fetch Latest Live Delhi Readings Now", type="primary"):
        with st.spinner("Querying Open-Meteo Air Quality API..."):
            res = fetch_live_delhi_aqi()
        if res["success"]:
            st.success(f"Fetched {len(res['records'])} live readings at {res['fetched_at_utc']}.")
        else:
            st.error(f"Live API unreachable: {res.get('error')}. Showing last saved live readings if available.")

    live_df = load_live_readings()
    if live_df.empty:
        st.warning("No live readings cached yet. Click the button above when internet access is available.")
        return

    latest_ts = live_df["api_timestamp_ist"].iloc[-1]
    fetched_ts = live_df["fetched_at_utc"].iloc[-1]
    source = live_df["source"].iloc[-1]
    st.markdown(f"**Data Source:** `{source}` | **API Timestamp (IST):** `{latest_ts}` | **Last Fetched (UTC):** `{fetched_ts}`")

    # Show latest snapshot per location
    latest_per_loc = live_df.drop_duplicates(subset=["location_name"], keep="last")
    st.subheader("Latest Readings by Location (Distinguishing Measurement Level)")
    st.caption(
        "Note: Open-Meteo provides atmospheric CAMS/ECMWF grid-level estimates (city/zone scale), "
        "which differ from physical ground-sensor CAAQMS station measurements."
    )
    st.dataframe(latest_per_loc, hide_index=True, width="stretch")

    st.subheader("Saved Live Observation Log")
    st.dataframe(live_df.tail(20), hide_index=True, width="stretch")


def main() -> None:
    if not CLEANED_DATA_PATH.exists() or not MODEL_METADATA_PATH.exists():
        st.error("Processed data or trained models not found. Please run `python main.py` first.")
        return

    df = get_cleaned_df()
    ts_df = get_ts_df()
    eda = get_json(str(REPORTS_DIR / "eda_summary.json"))
    ts_summary = get_json(str(REPORTS_DIR / "ts_summary.json"))
    meta = get_json(str(MODEL_METADATA_PATH))
    quality = get_json(str(QUALITY_REPORT_JSON))

    st.sidebar.title("Navigation")
    pages = [
        "1. Project Overview",
        "2. Historical AQI Analysis",
        "3. Pollutant Analysis",
        "4. Time Series Analysis",
        "5. AQI Forecasting",
        "6. Model Comparison",
        "7. About the Project",
        "8. Live AQI Monitoring",
    ]
    choice = st.sidebar.radio("Go to Page", pages)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Dataset:** 2015–2026 ({quality['raw_shape']['rows']:,} days)\n\n"
        f"**Best Model:** {meta['best_model']}\n\n"
        f"**Test Period:** {meta['split']['test_start']} to {meta['split']['test_end']}"
    )

    if choice == pages[0]:
        render_page_1_overview(df, eda, ts_summary, meta, quality)
    elif choice == pages[1]:
        render_page_2_historical(df, eda)
    elif choice == pages[2]:
        render_page_3_pollutants(df)
    elif choice == pages[3]:
        render_page_4_timeseries(ts_summary)
    elif choice == pages[4]:
        render_page_5_forecasting(ts_df, meta)
    elif choice == pages[5]:
        render_page_6_comparison(meta)
    elif choice == pages[6]:
        render_page_7_about()
    else:
        render_page_live_monitoring()


if __name__ == "__main__":
    main()
