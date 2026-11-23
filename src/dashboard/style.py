"""Presentation layer for the Streamlit dashboard.

Colours, type and radii come from `.streamlit/config.toml`. This module adds what
the theme cannot express: a page header, forecast cards, a compact AQI zone
legend and card surfaces for charts and metrics. It changes looks only.
"""
from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.config import AQI_ZONES, aqi_color, aqi_label

_CSS = """
<style>
:root {
  --canvas: #F4F7FB; --surface: #FFFFFF; --primary: #2F5BC2; --primary-soft: #E8F0FF;
  --ink: #1A2230; --muted: #565E6C; --faint: #808693;
  --border: #CCD1DB; --hairline: #E2E6EE;
  --ok: #1E7546; --ok-soft: #E1F7E7; --stale: #925B0C; --stale-soft: #FEF0D8;
  --shadow-rest: 0 1px 2px rgb(26 34 48 / .06);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; max-width: 1280px; }
p, li { line-height: 1.45; }

/* Header */
.aq-head { margin: 0 0 1.25rem; }
.aq-eyebrow { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center;
  font-size: 13px; color: var(--muted); margin-bottom: .5rem; }
.aq-chip { display: inline-flex; align-items: center; gap: .35rem; padding: 2px 10px;
  border-radius: 999px; font-weight: 600; font-size: 12px;
  background: var(--primary-soft); color: var(--primary); }
.aq-chip.ok { background: var(--ok-soft); color: var(--ok); }
.aq-chip.stale { background: var(--stale-soft); color: var(--stale); }
.aq-chip.ok::before, .aq-chip.stale::before { content: ""; width: 6px; height: 6px;
  border-radius: 50%; background: currentColor; }
.aq-head h1 { font-size: 28px; line-height: 1.2; font-weight: 700; margin: 0 0 .5rem;
  padding: 0; letter-spacing: -0.01em; color: var(--ink); }
.aq-summary { font-size: 16px; color: var(--muted); max-width: 80ch; margin: 0; text-wrap: pretty; }
.aq-summary strong { color: var(--ink); font-weight: 600; }

/* Forecast cards */
.aq-cards { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;
  margin: 0 0 1rem; }
.aq-card { background: var(--surface); border: 1px solid var(--hairline); border-radius: 12px;
  padding: 14px 16px 16px; box-shadow: var(--shadow-rest); min-width: 0; }
.aq-card.now { border-color: var(--border); }
.aq-label { font-size: 13px; color: var(--muted); font-weight: 500; }
.aq-value { font-size: 34px; font-weight: 700; color: var(--ink); line-height: 1.15;
  margin: 4px 0 2px; font-variant-numeric: tabular-nums; }
.aq-value span { font-size: 13px; font-weight: 500; color: var(--faint); margin-left: 4px; }
.aq-zone { display: flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 600;
  color: var(--ink); min-height: 20px; }
.aq-zone i, .aq-legend i { width: 10px; height: 10px; border-radius: 50%; flex: none;
  box-shadow: inset 0 0 0 1px rgb(26 34 48 / .15); }
.aq-scale { position: relative; display: flex; gap: 2px; height: 6px; margin: 12px 0 6px; }
.aq-scale s { flex: 1; border-radius: 3px; opacity: .85; }
.aq-scale b { position: absolute; top: -4px; width: 4px; height: 14px; margin-left: -2px;
  border-radius: 2px; background: var(--ink); box-shadow: 0 0 0 2px var(--surface); }
.aq-sub { font-size: 12px; color: var(--faint); font-variant-numeric: tabular-nums; }

/* Zone legend (sidebar) */
.aq-legend { list-style: none; padding: 0; margin: .25rem 0 0; }
.aq-legend li { display: flex; align-items: center; gap: 8px; font-size: 13px;
  color: var(--ink); padding: 3px 0; }
.aq-legend span { margin-left: auto; white-space: nowrap; padding-left: 8px; color: var(--faint); font-variant-numeric: tabular-nums; }

/* Alerts */
[data-testid="stAlertContainer"] { padding: .65rem .9rem; border-radius: 10px; }
[data-testid="stAlertContent"] p { font-size: 14px; line-height: 1.45; }

/* Metrics as cards */
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--hairline);
  border-radius: 12px; padding: 14px 16px; box-shadow: var(--shadow-rest); }
[data-testid="stMetricLabel"] p { font-size: 13px; color: var(--muted); font-weight: 500; }
[data-testid="stMetricValue"] { font-size: 26px; font-weight: 700; color: var(--ink);
  font-variant-numeric: tabular-nums; }

/* Tabs */
[data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--hairline); }
button[data-baseweb="tab"] { padding: .55rem .9rem; border-radius: 8px 8px 0 0; }
button[data-baseweb="tab"] p { font-size: 14px; font-weight: 500; color: var(--muted); }
button[data-baseweb="tab"]:hover p { color: var(--ink); }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--primary); font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: var(--primary); height: 2px; }
[data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1rem; }

/* Cards for charts, tables and expanders */
[data-testid="stPlotlyChart"] { background: var(--surface); border: 1px solid var(--hairline);
  border-radius: 12px; padding: 8px 8px 4px; box-shadow: var(--shadow-rest); }
[data-testid="stDataFrame"] { border: 1px solid var(--hairline); border-radius: 12px;
  overflow: hidden; }
[data-testid="stExpander"] details { background: var(--surface); border-color: var(--hairline);
  border-radius: 12px; }
[data-testid="stExpander"] summary p { font-weight: 500; }
[data-testid="stMain"] h3 { font-size: 16px; font-weight: 600; margin-top: .75rem; }

/* Sidebar */
[data-testid="stSidebar"] { border-right: 1px solid var(--hairline); }
.aq-side-title { font-size: 18px; font-weight: 700; color: var(--ink); margin: 0 0 .25rem; }
.aq-side-label { font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase;
  letter-spacing: .04em; margin: 1rem 0 .25rem; }

.aq-foot { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--hairline);
  font-size: 12px; color: var(--faint); }

@media (max-width: 900px) { .aq-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-left: 16px; padding-right: 16px; }
  .aq-head h1 { font-size: 22px; }
  .aq-summary { font-size: 15px; }
  .aq-value { font-size: 28px; }
}
</style>
"""


def apply() -> None:
    """Inject the style layer and a Plotly template that matches it. Call once per run."""
    pio.templates["aqi"] = go.layout.Template(layout=dict(
        font=dict(family="Public Sans, system-ui, sans-serif", color="#1A2230"),
        colorway=["#2F5BC2", "#D9822B", "#1E7546", "#8B8F99", "#7A5AC8", "#BA362E"],
    ))
    pio.templates.default = "plotly_white+aqi"
    st.markdown(_CSS, unsafe_allow_html=True)


def _zone_index(aqi: float) -> int:
    for i, (lo, hi, _, _) in enumerate(AQI_ZONES):
        if aqi <= hi:
            return i
    return len(AQI_ZONES) - 1


def _scale_pos(aqi: float) -> float:
    """Marker position (0-100 %) on a scale where every EPA zone has equal width."""
    i = _zone_index(aqi)
    lo, hi = AQI_ZONES[i][0], AQI_ZONES[i][1]
    frac = min(max((aqi - lo) / max(hi - lo, 1), 0.0), 1.0)
    return (i + frac) / len(AQI_ZONES) * 100


def header(city: str, pred: dict) -> None:
    """Page header: freshness, question, one-sentence answer."""
    age_minutes = pred.get("age_minutes")
    now = pred["current_aqi"]
    summary = (
        f'Air is <strong>{escape(aqi_label(now))}</strong> now (AQI <strong>{now:.0f}</strong>). '
        f'Forecast: <strong>{pred["aqi_24h"]:.0f}</strong> tomorrow, '
        f'<strong>{pred["aqi_48h"]:.0f}</strong> in 2 days and '
        f'<strong>{pred["aqi_72h"]:.0f}</strong> in 3 days.'
    )
    if pred.get("error"):
        summary = "The forecast is not available right now."
    if pred.get("error") or age_minutes is None:
        chip = '<span class="aq-chip stale">Forecast unavailable</span>'
    elif pred.get("stale"):
        chip = f'<span class="aq-chip stale">Delayed · {age_minutes / 60:.1f} h old</span>'
    else:
        chip = f'<span class="aq-chip ok">Live · updated {age_minutes:.0f} min ago</span>'
    st.markdown(
        f"""
<div class="aq-head">
  <div class="aq-eyebrow">{chip}<span>US EPA AQI · forecasts every hour, models retrained daily</span></div>
  <h1>{escape(city.title())} air quality, next 3 days</h1>
  <p class="aq-summary">{summary}</p>
</div>
""",
        unsafe_allow_html=True,
    )


def forecast_cards(items: list[tuple[str, float, str]]) -> None:
    """Row of AQI cards. items = [(label, aqi, sub-line)]; the first is 'now'."""
    segs = "".join(f'<s style="background:{c}"></s>' for *_, c in AQI_ZONES)
    cards = []
    for k, (label, aqi, sub) in enumerate(items):
        cards.append(
            f'<div class="aq-card{" now" if k == 0 else ""}">'
            f'<div class="aq-label">{escape(label)}</div>'
            f'<div class="aq-value">{aqi:.0f}<span>AQI</span></div>'
            f'<div class="aq-zone"><i style="background:{aqi_color(aqi)}"></i>{escape(aqi_label(aqi))}</div>'
            f'<div class="aq-scale" role="img" aria-label="AQI {aqi:.0f} on the EPA scale">{segs}'
            f'<b style="left:{_scale_pos(aqi):.1f}%"></b></div>'
            f'<div class="aq-sub">{escape(sub)}</div></div>'
        )
    st.markdown(f'<div class="aq-cards">{"".join(cards)}</div>', unsafe_allow_html=True)


def sidebar(city: str) -> None:
    st.markdown(
        f'<p class="aq-side-title">AQI Predictor</p>'
        f'<p style="font-size:13px;color:#565E6C;margin:0">{escape(city.title())} · '
        f'forecasts refresh hourly</p>',
        unsafe_allow_html=True,
    )


def zone_legend() -> None:
    rows = "".join(
        f'<li><i style="background:{c}"></i>{escape(label)}<span>{lo}–{hi}</span></li>'
        for lo, hi, label, c in AQI_ZONES
    )
    st.markdown(f'<p class="aq-side-label">EPA AQI zones</p><ul class="aq-legend">{rows}</ul>',
                unsafe_allow_html=True)


def footer(text: str) -> None:
    st.markdown(f'<div class="aq-foot">{escape(text)}</div>', unsafe_allow_html=True)
