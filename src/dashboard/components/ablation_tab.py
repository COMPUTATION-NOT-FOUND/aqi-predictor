"""
Self-maintained ablation study dashboard.

Reads results from MongoDB ablation_results collection (written by
ablation_features.run_ablation and ablation_backfill.run_ablation).
Falls back to MLflow for local development when MongoDB is unavailable.
Auto-updates whenever the training pipeline runs.
"""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))
from src.config import MLFLOW_TRACKING_URI


def _load_feature_ablation_from_mongo() -> tuple[float, list[str], list[float]]:
    """Return (baseline_rmse, groups, deltas) from MongoDB, or empty on failure."""
    try:
        from src.db import get_db
        doc = get_db()["ablation_results"].find_one({"_id": "feature_ablation"})
        if not doc or "groups" not in doc:
            return 0.0, [], []
        baseline = float(doc.get("baseline_rmse", 0.0))
        groups  = [g["group"]      for g in doc["groups"]]
        deltas  = [float(g["rmse_delta"]) for g in doc["groups"]]
        return baseline, groups, deltas
    except Exception:
        return 0.0, [], []


def _load_backfill_ablation_from_mongo() -> tuple[list[str], list[float]]:
    """Return (strategies, rmses) from MongoDB, or empty on failure."""
    try:
        from src.db import get_db
        doc = get_db()["ablation_results"].find_one({"_id": "backfill_ablation"})
        if not doc or "strategies" not in doc:
            return [], []
        strategies = [s["strategy"] for s in doc["strategies"]]
        rmses      = [float(s["rmse"]) for s in doc["strategies"]]
        return strategies, rmses
    except Exception:
        return [], []


def _load_feature_ablation_from_mlflow() -> tuple[float, list[str], list[float]]:
    """Fallback: load feature ablation from local MLflow (dev only)."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        exp = mlflow.get_experiment_by_name("feature_ablation")
        if exp is None:
            return 0.0, [], []
        runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
        if runs.empty or "params.dropped_group" not in runs.columns:
            return 0.0, [], []
        baseline_rows = runs[runs["params.dropped_group"] == "none"]
        ablation_rows = runs[runs["params.dropped_group"] != "none"]
        baseline_rmse = float(baseline_rows["metrics.rmse"].iloc[0]) if not baseline_rows.empty else 0.0
        groups = ablation_rows["params.dropped_group"].tolist()
        deltas = (ablation_rows["metrics.rmse"] - baseline_rmse).tolist()
        return baseline_rmse, groups, deltas
    except Exception:
        return 0.0, [], []


def _load_backfill_ablation_from_mlflow() -> tuple[list[str], list[float]]:
    """Fallback: load backfill ablation from local MLflow (dev only)."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        exp = mlflow.get_experiment_by_name("backfill_ablation")
        if exp is None:
            return [], []
        runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
        if runs.empty or "params.strategy" not in runs.columns:
            return [], []
        return runs["params.strategy"].tolist(), runs["metrics.rmse"].tolist()
    except Exception:
        return [], []


def build_ablation_charts() -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Error change when inputs are removed", "Error by gap-filling method"],
        horizontal_spacing=0.18,
    )

    # ── Feature ablation — MongoDB first, MLflow fallback ─────────────────────
    baseline_rmse, feat_groups, feat_deltas = _load_feature_ablation_from_mongo()
    if not feat_groups:
        baseline_rmse, feat_groups, feat_deltas = _load_feature_ablation_from_mlflow()

    if feat_groups:
        order = sorted(range(len(feat_groups)), key=lambda i: feat_deltas[i])
        feat_groups = [feat_groups[i].replace("_", " ") for i in order]
        feat_deltas = [feat_deltas[i] for i in order]
        colors = ["#2F5BC2" if d > 0 else "#BA362E" for d in feat_deltas]
        fig.add_trace(go.Bar(
            y=feat_groups, x=feat_deltas, orientation="h",
            marker_color=colors,
            name="RMSE increase when group dropped",
            hovertemplate="%{y}: %{x:+.2f} RMSE<extra></extra>",
        ), row=1, col=1)
        fig.add_vline(x=0, line_color="#808693", row=1, col=1)
    else:
        fig.add_trace(go.Bar(
            x=["No data yet"], y=[0],
            marker_color=["#E2E6EE"],
            showlegend=False,
        ), row=1, col=1)
        fig.add_annotation(
            text="Available after the next training run",
            xref="paper", yref="paper",
            x=0.22, y=0.5,
            font=dict(color="#565E6C", size=13),
            showarrow=False,
        )

    # ── Backfill ablation — MongoDB first, MLflow fallback ────────────────────
    back_strategies, back_rmses = _load_backfill_ablation_from_mongo()
    if not back_strategies:
        back_strategies, back_rmses = _load_backfill_ablation_from_mlflow()

    if back_strategies:
        min_rmse = min(back_rmses)
        colors_b = ["#1E7546" if r == min_rmse else "#8B8F99" for r in back_rmses]
        fig.add_trace(go.Bar(
            x=[b.replace("_", " ") for b in back_strategies], y=back_rmses,
            text=[f"{r:.1f}" for r in back_rmses], textposition="outside", cliponaxis=False,
            marker_color=colors_b,
            name="RMSE by backfill strategy",
            hovertemplate="%{x}: RMSE=%{y:.2f}<extra></extra>",
        ), row=1, col=2)
    else:
        fig.add_trace(go.Bar(
            x=["No data yet"], y=[0],
            marker_color=["#E2E6EE"],
            showlegend=False,
        ), row=1, col=2)
        fig.add_annotation(
            text="Available after the next training run",
            xref="paper", yref="paper",
            x=0.78, y=0.5,
            font=dict(color="#565E6C", size=12),
            align="center",
            showarrow=False,
        )

    fig.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#1A2230"),
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=60),
        height=420,
    )
    fig.update_yaxes(automargin=True, row=1, col=1,
                     gridcolor="#E2E6EE", zerolinecolor="#CCD1DB")
    fig.update_yaxes(title_text="RMSE", row=1, col=2,
                     gridcolor="#E2E6EE")
    fig.update_xaxes(title_text="RMSE change (AQI)", gridcolor="#E2E6EE", row=1, col=1)
    return fig
