"""Plotly visualisations for AgniDrishti dashboard."""
from __future__ import annotations

import plotly.graph_objects as go
import pandas as pd

from src.ladder import InstabilityLadderState, STATE_COLORS


def build_ladder_gauge(
    state: InstabilityLadderState,
    fai: float,
    nri_sigma: float,
) -> go.Figure:
    """Dual gauge showing FAI (0-1) and NRI (0-5σ)."""
    state_names = [s.name for s in InstabilityLadderState]
    state_idx = state_names.index(state.name)
    color = STATE_COLORS[state]

    fig = go.Figure()

    # FAI gauge
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=round(fai, 3),
            title={"text": "FAI", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 1], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 0.28], "color": "#2ecc71"},
                    {"range": [0.28, 0.45], "color": "#f1c40f"},
                    {"range": [0.45, 0.60], "color": "#e67e22"},
                    {"range": [0.60, 0.75], "color": "#e74c3c"},
                    {"range": [0.75, 1.0], "color": "#cc785c"},
                ],
                "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.75, "value": fai},
            },
            domain={"x": [0, 0.45], "y": [0, 1]},
        )
    )

    # NRI gauge
    nri_clamped = max(0.0, min(nri_sigma, 5.0))
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=round(nri_sigma, 2),
            number={"suffix": "σ"},
            title={"text": "NRI", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 5], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 0.7], "color": "#2ecc71"},
                    {"range": [0.7, 1.2], "color": "#f1c40f"},
                    {"range": [1.2, 2.0], "color": "#e67e22"},
                    {"range": [2.0, 3.0], "color": "#e74c3c"},
                    {"range": [3.0, 5.0], "color": "#cc785c"},
                ],
                "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.75, "value": nri_clamped},
            },
            domain={"x": [0.55, 1.0], "y": [0, 1]},
        )
    )

    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
        annotations=[
            dict(
                text=f"<b>{state.name}</b>",
                x=0.5, y=-0.05,
                xref="paper", yref="paper",
                showarrow=False,
                font={"size": 16, "color": color},
            )
        ],
    )
    return fig


def build_lightcurve(
    frame: pd.DataFrame,
    events: pd.DataFrame,
    source_label: str = "goes_fermi_proxy",
) -> go.Figure:
    """Multi-panel light curve: SXR flux, FAI, NRI-σ with event markers."""
    fig = go.Figure()

    # SXR
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["sxr_b"],
            name="SXR-B (W/m²)",
            line={"color": "#cc785c", "width": 1.5},
            yaxis="y1",
        )
    )

    # FAI
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["fai"],
            name="FAI",
            line={"color": "#3498db", "width": 1.5, "dash": "dot"},
            yaxis="y2",
        )
    )

    # NRI-sigma
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["nri_sigma"],
            name="NRI (σ)",
            line={"color": "#9b59b6", "width": 1.5, "dash": "dash"},
            yaxis="y3",
        )
    )

    # Event markers
    if not events.empty:
        for _, ev in events.iterrows():
            fig.add_vline(
                x=pd.Timestamp(ev["peak_time"]),
                line={"color": "#e74c3c", "width": 1, "dash": "dot"},
                annotation_text=ev.get("goes_class", ""),
                annotation_position="top",
            )

    sxr_label = "CZT counts/s" if source_label == "real_aditya_l1" else "SXR-B (W/m²)"

    fig.update_layout(
        height=360,
        margin=dict(l=60, r=60, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(245,240,232,0.3)",
        legend={"orientation": "h", "y": 1.06},
        font={"family": "Inter, sans-serif", "size": 12},
        yaxis=dict(title=sxr_label, type="log", domain=[0, 0.33]),
        yaxis2=dict(title="FAI", domain=[0.36, 0.65], range=[0, 1]),
        yaxis3=dict(title="NRI (σ)", domain=[0.68, 1.0]),
        xaxis=dict(title="UTC"),
    )
    return fig
