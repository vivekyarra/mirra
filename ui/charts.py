from __future__ import annotations

from typing import Any

import plotly.graph_objects as go


def build_bias_radar(fingerprint: dict[str, Any]) -> go.Figure:
    parity_gaps = [value for key, value in fingerprint.items() if key.endswith("_parity_gap")]
    metrics = [
        "Demographic parity",
        "Counterfactual drift",
        "Intersectional amplification",
    ]
    radar_values = [
        min(1.0, sum(parity_gaps) / max(1, len(parity_gaps))),
        min(1.0, 1.0 - fingerprint["counterfactual_consistency_score"]),
        min(1.0, max(0.0, fingerprint["intersectional_amplification_index"] / 20)),
    ]

    fig = go.Figure(
        go.Scatterpolar(
            r=radar_values + [radar_values[0]],
            theta=metrics + [metrics[0]],
            fill="toself",
            fillcolor="rgba(197, 90, 61, 0.24)",
            line={"color": "#C55A3D", "width": 3},
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        polar={
            "bgcolor": "rgba(0,0,0,0)",
            "radialaxis": {
                "visible": True,
                "range": [0, 1],
                "tickfont": {"color": "#182033"},
                "gridcolor": "rgba(24,32,51,0.16)",
            },
            "angularaxis": {"tickfont": {"color": "#182033", "size": 13}},
        },
        margin={"l": 30, "r": 30, "t": 30, "b": 20},
        height=360,
        showlegend=False,
    )
    return fig


def build_approval_chart(fingerprint: dict[str, Any]) -> go.Figure:
    bars = []
    for key, value in fingerprint.items():
        if not key.endswith("_approval_rates"):
            continue
        attr_name = key.replace("_approval_rates", "").replace("_", " ").title()
        for group, rate in value.items():
            bars.append((attr_name, group, rate * 100))

    fig = go.Figure()
    for attr_name in sorted({item[0] for item in bars}):
        attr_rows = [item for item in bars if item[0] == attr_name]
        fig.add_trace(
            go.Bar(
                name=attr_name,
                x=[item[1] for item in attr_rows],
                y=[item[2] for item in attr_rows],
            )
        )

    fig.update_layout(
        barmode="group",
        height=360,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 20, "r": 20, "t": 20, "b": 70},
        yaxis={"title": "Approval rate (%)", "gridcolor": "rgba(24,32,51,0.12)"},
        xaxis={"tickangle": -28},
        legend={"orientation": "h", "y": 1.18},
    )
    return fig
