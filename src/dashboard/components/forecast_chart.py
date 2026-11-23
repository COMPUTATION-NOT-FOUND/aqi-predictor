"""
Charts and accuracy figures for the Forecast tab.

build_outlook_chart()    last days observed, joined to the 24/48/72 h forecast
build_trackrecord_chart()  real past forecasts against what was then observed
build_hindcast_chart()   out-of-fold predictions from the last training run

accuracy() scores forecasts in plain units. Skill is Murphy (1988):
1 - RMSE_model / RMSE_persistence, where persistence is the AQI observed at the
moment the forecast was made.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import AQI_ZONES

_OBSERVED, _FORECAST = "#2F5BC2", "#C2611A"
_INK, _FAINT, _HAIRLINE = "#1A2230", "#565E6C", "#E2E6EE"
_ZONE_SHORT = {"Unhealthy for Sensitive": "Sensitive groups"}


def _num(values) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _time(values) -> pd.Series:
    return pd.to_datetime(values, utc=True, errors="coerce")


def _figure(values, height: int = 360) -> go.Figure:
    """Empty AQI chart with EPA zone bands, scaled to the data rather than 0-500."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    top = min(500.0, max(110.0, float(v.max()) * 1.15)) if v.size else 200.0
    fig = go.Figure()
    for i, (lo, hi, label, color) in enumerate(AQI_ZONES):
        base = 0 if i == 0 else AQI_ZONES[i - 1][1]
        if base >= top:
            break
        fig.add_hrect(y0=base, y1=min(hi, top), fillcolor=color, opacity=0.08, line_width=0,
                      layer="below")
        if min(hi, top) - base > top * 0.06:
            fig.add_annotation(x=1.005, xref="x domain", y=(base + min(hi, top)) / 2, yanchor="middle",
                               text=_ZONE_SHORT.get(label, label), showarrow=False, xanchor="left",
                               font={"size": 11, "color": _FAINT})
    fig.update_layout(
        xaxis=dict(gridcolor=_HAIRLINE, zeroline=False),
        yaxis=dict(title="AQI", range=[0, top], gridcolor=_HAIRLINE, zeroline=False),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font={"color": _INK},
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font={"size": 12}),
        margin=dict(l=50, r=100, t=36, b=32), hovermode="x unified", height=height,
    )
    return fig


def _line(fig, x, y, name, color, dash=None, width=2):
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name=name, line=dict(color=color, width=width, dash=dash),
        hovertemplate="%{y:.0f}<extra>" + name + "</extra>",
    ))


def build_outlook_chart(pred: dict, history: pd.DataFrame | None, days: int = 4) -> go.Figure:
    """Recent observations flowing into the forecast, on one time axis."""
    made_at = pred.get("predicted_at")
    made_at = made_at if isinstance(made_at, datetime) else datetime.now(timezone.utc)
    if made_at.tzinfo is None:
        made_at = made_at.replace(tzinfo=timezone.utc)

    hist = pd.DataFrame(columns=["timestamp", "aqi"])
    if history is not None and not history.empty and {"timestamp", "aqi"} <= set(history.columns):
        hist = pd.DataFrame({"timestamp": _time(history["timestamp"]), "aqi": _num(history["aqi"])})
        hist = hist.dropna().sort_values("timestamp")
        hist = hist[hist["timestamp"] >= made_at - timedelta(days=days)]

    times = [made_at + timedelta(hours=h) for h in (0, 24, 48, 72)]
    values = [pred["current_aqi"], pred["aqi_24h"], pred["aqi_48h"], pred["aqi_72h"]]
    lo, hi = pred.get("lower_24h") or 0, pred.get("upper_24h") or 0
    has_range = hi > lo

    fig = _figure([*hist["aqi"], *values, hi if has_range else 0])
    if not hist.empty:
        _line(fig, hist["timestamp"], hist["aqi"], "Observed", _OBSERVED)
    if has_range:
        fig.add_trace(go.Scatter(
            x=[times[1]], y=[values[1]], mode="markers", showlegend=False,
            marker=dict(size=1, color=_FORECAST), hoverinfo="skip",
            error_y=dict(type="data", symmetric=False, array=[max(hi - values[1], 0)],
                         arrayminus=[max(values[1] - lo, 0)], color=_FORECAST,
                         thickness=2, width=8),
        ))
    fig.add_trace(go.Scatter(
        x=times, y=values, mode="lines+markers+text", name="Forecast",
        line=dict(color=_FORECAST, width=2.5, dash="dot"),
        marker=dict(size=9, color=_FORECAST, line=dict(color="#FFFFFF", width=1.5)),
        text=["", *[f"{v:.0f}" for v in values[1:]]], textposition=["top right", "top right", "top center", "top center"],
        cliponaxis=False,
        textfont={"size": 13, "color": _INK},
        hovertemplate="%{y:.0f}<extra>Forecast</extra>",
    ))
    fig.add_shape(type="line", x0=made_at, x1=made_at, yref="y domain", y0=0, y1=1,
                  line=dict(color=_FAINT, dash="dot", width=1.5))
    fig.update_xaxes(range=[hist["timestamp"].min() if not hist.empty else made_at,
                            times[-1] + timedelta(hours=10)])
    return fig


def accuracy(observed, predicted, persistence) -> dict | None:
    """Scores on rows where all three values exist, so model and baseline compare fairly."""
    o, p, b = (np.asarray(_num(pd.Series(v)), dtype=float)
               for v in (observed, predicted, persistence))
    ok = np.isfinite(o) & np.isfinite(p) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    o, p, b = o[ok], p[ok], b[ok]
    naive = float(np.sqrt(np.mean((o - b) ** 2)))
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(np.abs(o - p))),
        "naive_mae": float(np.mean(np.abs(o - b))),
        "skill": 1 - float(np.sqrt(np.mean((o - p) ** 2))) / naive if naive else None,
    }


def build_trackrecord_chart(track: dict, horizon: int) -> go.Figure:
    """Forecasts actually issued `horizon` hours ahead, against the observed AQI."""
    observed, pairs = track["observed"], track["pairs"]
    sub = pairs[pairs["horizon"] == horizon].sort_values("target_ts")
    fig = _figure([*_num(observed["aqi"]), *_num(sub["predicted"])], height=320)
    _line(fig, _time(observed["timestamp"]), _num(observed["aqi"]), "Observed", _OBSERVED)
    _line(fig, _time(sub["target_ts"]), _num(sub["predicted"]),
          f"Forecast {horizon} h earlier", _FORECAST, dash="dot")
    return fig


def hindcast_frame(oof: pd.DataFrame | None) -> pd.DataFrame:
    """Out-of-fold rows with the naive baseline: the value observed 24 h before."""
    if oof is None or oof.empty or not {"timestamp", "observed", "predicted"} <= set(oof.columns):
        return pd.DataFrame()
    df = pd.DataFrame({"timestamp": _time(oof["timestamp"]), "observed": _num(oof["observed"]),
                       "predicted": _num(oof["predicted"])})
    df = df.dropna().drop_duplicates("timestamp").sort_values("timestamp")
    before = df.set_index("timestamp")["observed"]
    df["persistence"] = before.reindex(df["timestamp"] - pd.Timedelta(hours=24)).to_numpy()
    return df.reset_index(drop=True)


def build_hindcast_chart(df: pd.DataFrame) -> go.Figure:
    """Predictions on dates held out of training, against what was observed."""
    fig = _figure([*df["observed"], *df["predicted"]], height=320)
    _line(fig, df["timestamp"], df["observed"], "Observed", _OBSERVED, width=1.5)
    _line(fig, df["timestamp"], df["predicted"], "Predicted 24 h ahead", _FORECAST, width=1.5)
    return fig
