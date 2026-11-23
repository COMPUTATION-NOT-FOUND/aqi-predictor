"""
Pearls AQI Predictor — Streamlit dashboard (Streamlit Community Cloud entry point).

Reads everything from MongoDB; never runs model inference live. The 3-day forecast is
precomputed hourly by src/feature_pipeline/predict.py and read here (cached).

Tabs: Forecast · Models · What helps accuracy · What drives the forecast.

Local run:  streamlit run app.py
Deploy:     Streamlit Community Cloud — main file app.py, secrets set in the UI.
"""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from src.config import DEFAULT_CITY
from src.dashboard.inference import (
    load_latest_prediction,
    get_recent_features,
    load_forecast_trackrecord,
    load_oof_predictions,
    load_all_models_metadata,
    load_shap_data,
)
from src.dashboard.components.alerts import alert_for
from src.dashboard.components.forecast_chart import (
    accuracy,
    build_hindcast_chart,
    build_outlook_chart,
    build_trackrecord_chart,
    hindcast_frame,
)
from src.dashboard.components.leaderboard import (
    leaderboard_dataframe, build_radar_chart, METRIC_GLOSSARY,
)
from src.dashboard.components.shap_plot import build_shap_bar
from src.dashboard.components.ablation_tab import build_ablation_charts
from src.dashboard import style

st.set_page_config(page_title="AQI Predictor", page_icon=":material/air:", layout="wide")
style.apply()

_PLOTLY = {"width": "stretch", "config": {"displayModeBar": False}}


def _fmt(value, decimals: int = 3) -> str:
    """Format a metric value, tolerating None / non-numeric."""
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return "—"


def _style_rows(row: pd.Series) -> list:
    """Row styler for the leaderboard: gold champion row, red negative skill."""
    is_champ = "CHAMPION" in str(row.get("Status", ""))
    styles = []
    for col in row.index:
        css = ""
        if is_champ:
            css = "background-color:#FEF0D8;color:#925B0C;font-weight:bold"
        if col == "Skill":
            try:
                if float(row[col]) < 0:
                    css = (css + ";" if css else "") + "color:#BA362E"
            except (TypeError, ValueError):
                pass
        styles.append(css)
    return styles


# ─── Cached data loaders (TTL 10 min; sidebar Refresh clears all) ──────────────

@st.cache_data(ttl=600, show_spinner=False)
def c_prediction(city: str) -> dict:
    return load_latest_prediction(city)


@st.cache_data(ttl=600, show_spinner=False)
def c_history(city: str) -> pd.DataFrame:
    return get_recent_features(city, n=200)


@st.cache_data(ttl=600, show_spinner=False)
def c_trackrecord(city: str) -> dict:
    return load_forecast_trackrecord(city)


@st.cache_data(ttl=600, show_spinner=False)
def c_oof(city: str) -> pd.DataFrame:
    return load_oof_predictions(city)


@st.cache_data(ttl=600, show_spinner=False)
def c_metadata() -> list:
    return load_all_models_metadata()


@st.cache_data(ttl=600, show_spinner=False)
def c_shap() -> dict:
    return load_shap_data()


@st.cache_data(ttl=600, show_spinner=False)
def c_ablation_fig():
    return build_ablation_charts()


# ─── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    style.sidebar(DEFAULT_CITY)
    if st.button("Refresh data", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    style.zone_legend()

city = DEFAULT_CITY
pred = c_prediction(city)
# Zones are defined on whole numbers, so round once and show the same value everywhere.
for _k in ("current_aqi", "aqi_24h", "aqi_48h", "aqi_72h", "lower_24h", "upper_24h"):
    pred[_k] = float(round(pred.get(_k) or 0))
style.header(city, pred)

tab_forecast, tab_board, tab_ablation, tab_shap = st.tabs([
    ":material/insights: Forecast",
    ":material/leaderboard: Models",
    ":material/science: What helps accuracy",
    ":material/query_stats: What drives the forecast",
])


# ─── Tab 1 — Forecast ──────────────────────────────────────────────────────────

def _accuracy_row(score: dict | None, naive_label: str) -> None:
    """Model error beside the naive forecast's error, in AQI points."""
    if not score:
        st.caption("Not enough scored forecasts yet.")
        return
    c = st.columns(4)
    c[0].metric("Average miss", f"{score['mae']:.0f} AQI")
    c[1].metric(naive_label, f"{score['naive_mae']:.0f} AQI")
    skill = score["skill"]
    c[2].metric("Skill vs naive", "—" if skill is None else f"{skill:+.0%}",
                help="How much smaller the model's error (RMSE) is than simply assuming "
                     "the AQI will not change. Above 0% beats that naive forecast.")
    c[3].metric("Forecasts scored", f"{score['n']:,}")


@st.fragment
def _track_record(track: dict) -> None:
    pairs = track["pairs"]
    if pairs.empty:
        st.info("No scored forecasts yet. Each forecast is scored once its target time arrives.",
                icon=":material/hourglass_empty:")
        return
    available = [h for h in (24, 48, 72) if (pairs["horizon"] == h).any()]
    horizon = st.segmented_control("Forecast made", available, default=available[0],
                                   format_func=lambda h: f"{h} h ahead", required=True)
    sub = pairs[pairs["horizon"] == horizon]
    _accuracy_row(accuracy(sub["observed"], sub["predicted"], sub["persistence"]),
                  "Assuming no change")
    st.plotly_chart(build_trackrecord_chart(track, horizon), **_PLOTLY)


with tab_forecast:
    if pred.get("error"):
        st.warning(pred["error"], icon=":material/hourglass_empty:")
    else:
        if pred.get("stale"):
            age_h = (pred.get("age_minutes") or 0) / 60.0
            st.info(f"The latest forecast is {age_h:.1f} h old. The hourly update may be delayed.",
                    icon=":material/schedule:")

        horizons = [("now", pred["current_aqi"]), ("tomorrow", pred["aqi_24h"]),
                    ("in 2 days", pred["aqi_48h"]), ("in 3 days", pred["aqi_72h"])]
        when, worst = max(horizons, key=lambda t: t[1])
        alert = alert_for(worst)
        if alert:
            st.error(f"**{alert['label']} air {when} (AQI {alert['aqi']:.0f}).** {alert['message']}",
                     icon=":material/warning:")

        lo24, hi24 = pred["lower_24h"], pred["upper_24h"]
        style.forecast_cards([
            ("Now", pred["current_aqi"], "Latest observation"),
            ("Tomorrow (24 h)", pred["aqi_24h"],
             f"90% range {lo24:.0f}–{hi24:.0f}" if hi24 > lo24 else "Point forecast"),
            ("In 2 days (48 h)", pred["aqi_48h"], "Point forecast"),
            ("In 3 days (72 h)", pred["aqi_72h"], "Point forecast"),
        ])

        st.subheader("Recent days and the next 72 hours")
        st.plotly_chart(build_outlook_chart(pred, c_history(city)), **_PLOTLY)
        if pred.get("predicted_at") is not None:
            st.caption(f"Times are UTC. Forecast made {pred['predicted_at']:%d %b %Y, %H:%M} "
                       f"by {pred.get('model_version') or 'the champion model'}. The bar at 24 h "
                       "is the range expected to hold the real value 9 times out of 10.")

    st.subheader("How close have past forecasts been?")
    _track_record(c_trackrecord(city))

    hind = hindcast_frame(c_oof(city))
    if not hind.empty:
        with st.expander("Longer test on held-out history", icon=":material/history:"):
            st.caption("24-hour predictions for dates kept out of training. This covers a longer "
                       "period than the live record above and only the easiest horizon, so it "
                       "can look better than the Models tab.")
            _accuracy_row(accuracy(hind["observed"], hind["predicted"], hind["persistence"]),
                          "Assuming no change")
            st.plotly_chart(build_hindcast_chart(hind), **_PLOTLY)


# ─── Tab 2 — Leaderboard ────────────────────────────────────────────────────────

with tab_board:
    st.subheader("Which model makes the forecast")
    st.caption("Every model is retrained daily. The champion must beat the naive 'no change' "
               "forecast, follow real rises and falls (IoA ≥ 0.15) and not overfit; TOPSIS then "
               "ranks the models that pass. Lower RMSE is better; higher is better for the rest.")

    metadata = c_metadata()
    df, champion = leaderboard_dataframe(metadata)

    if champion:
        st.markdown(f"#### :material/workspace_premium: Champion — {champion.get('name', '—')}")
        m = st.columns(5)
        m[0].metric("TOPSIS", _fmt(champion.get("topsis_score")))
        m[1].metric("RMSE", _fmt(champion.get("rmse"), 1))
        m[2].metric("OOF RMSE", _fmt(champion.get("oof_rmse"), 1))
        m[3].metric("IoA", _fmt(champion.get("ioa")))
        m[4].metric("Skill", _fmt(champion.get("skill_score")))

    if not df.empty:
        st.dataframe(df.style.apply(_style_rows, axis=1).format(
                         {c: "{:.1f}" if "RMSE" in c else "{:.3f}" for c in
                          df.select_dtypes("number").columns if df[c].dtype != bool}, na_rep="—"),
                     width="stretch", hide_index=True)
    else:
        st.info("No models yet. They appear after the first training run.")

    with st.expander("Metric definitions", icon=":material/menu_book:"):
        st.dataframe(pd.DataFrame(METRIC_GLOSSARY), width="stretch", hide_index=True)

    radar = build_radar_chart(metadata)
    if radar is not None:
        with st.expander("Compare the top models", icon=":material/hub:"):
            st.caption("Each axis runs from the worst model (centre) to the best (edge).")
            st.plotly_chart(radar, **_PLOTLY)


# ─── Tab 3 — Ablation Study ─────────────────────────────────────────────────────

with tab_ablation:
    st.subheader("Which inputs help accuracy")
    st.caption("Updated by the daily training run. Left: how much the error (RMSE) changes when a "
               "group of inputs is removed. To the right of zero the group helps; to the left it "
               "hurts. Right: the error with each way of filling gaps in the data.")
    st.plotly_chart(c_ablation_fig(), **_PLOTLY)


# ─── Tab 4 — Feature Importance (SHAP) ──────────────────────────────────────────

with tab_shap:
    st.subheader("What drives the forecast")
    st.caption("Average size of each input's effect on the prediction (mean absolute SHAP value) "
               "for the best tree-based model. A longer bar means more influence.")
    st.plotly_chart(build_shap_bar(c_shap(), top_n=15), **_PLOTLY)


# ─── Footer ─────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def c_storage():
    try:
        from src.db import storage_stats
        return storage_stats()
    except Exception:
        return None


_s = c_storage()
_storage = (f"Database: {_s['storage_mb'] + _s['index_mb']:.1f} MB of the 512 MB free tier "
            f"({_s['objects']:,} documents)." if _s else "Database size unavailable.")
style.footer(
    f"{_storage} Code written with AI assistance and reviewed by the author. "
    "Forecasts are experimental; for health decisions use official sources."
)
