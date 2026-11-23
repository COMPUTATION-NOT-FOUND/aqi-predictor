import numpy as np
import plotly.graph_objects as go


def build_shap_bar(shap_data: dict, top_n: int = 10) -> go.Figure:
    if not shap_data or "shap_values" not in shap_data:
        return go.Figure().update_layout(
            title="Not available until the next training run",
            paper_bgcolor="#FFFFFF", font=dict(color="#1A2230"),
        )

    sv    = np.asarray(shap_data["shap_values"])
    names = shap_data.get("feature_names", [f"f{i}" for i in range(sv.shape[-1])])

    # Mean absolute SHAP across samples (and targets if multi-output)
    if sv.ndim == 3:
        mean_shap = np.mean(np.abs(sv), axis=(0, 1))
    else:
        mean_shap = np.mean(np.abs(sv), axis=0)

    if len(mean_shap) != len(names):
        names = [f"f{i}" for i in range(len(mean_shap))]

    idx  = np.argsort(mean_shap)[-top_n:]
    vals = mean_shap[idx]
    feat = [names[i] for i in idx]

    fig = go.Figure(go.Bar(
        x=vals, y=feat, orientation="h",
        marker_color="#2F5BC2",
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title="Average effect on the prediction",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#1A2230"),
        margin=dict(l=20, r=20, t=20, b=40),
        height=max(280, 28 * len(vals) + 60),
        xaxis=dict(gridcolor="#E2E6EE"),
    )
    return fig
