from __future__ import annotations

from typing import Any

import streamlit as st


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        :root {
            --mirra-ink: #182033;
            --mirra-soft-ink: #44506a;
            --mirra-sand: #f6f1e8;
            --mirra-warm: #e8ddcb;
            --mirra-accent: #c55a3d;
            --mirra-accent-deep: #8f2f24;
            --mirra-success: #1f7a52;
            --mirra-warn: #b76d1a;
            --mirra-danger: #a82e2a;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(197, 90, 61, 0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(24, 32, 51, 0.1), transparent 24%),
                linear-gradient(180deg, #fbf7f0 0%, #f6f1e8 100%);
        }

        html, body, [class*="css"] {
            font-family: "IBM Plex Sans", sans-serif;
            color: var(--mirra-ink);
        }

        h1, h2, h3, .mirra-wordmark {
            font-family: "Space Grotesk", sans-serif;
            letter-spacing: -0.03em;
        }

        .mirra-hero {
            padding: 1.8rem 1.8rem 1.6rem 1.8rem;
            border: 1px solid rgba(24, 32, 51, 0.08);
            border-radius: 28px;
            background: linear-gradient(135deg, rgba(24, 32, 51, 0.96), rgba(41, 52, 76, 0.92));
            color: #fdf9f2;
            box-shadow: 0 18px 50px rgba(24, 32, 51, 0.16);
            margin-bottom: 1.2rem;
        }

        .mirra-wordmark {
            font-size: 3rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }

        .mirra-hero p {
            color: rgba(253, 249, 242, 0.82);
            font-size: 1rem;
            max-width: 58rem;
            margin-bottom: 0;
        }

        .mirra-chip-row {
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin-top: 1rem;
        }

        .mirra-chip {
            display: inline-block;
            padding: 0.45rem 0.75rem;
            border-radius: 999px;
            background: rgba(253, 249, 242, 0.09);
            border: 1px solid rgba(253, 249, 242, 0.12);
            font-size: 0.85rem;
        }

        .mirra-card {
            padding: 1rem 1.1rem;
            border-radius: 22px;
            background: rgba(255, 255, 255, 0.66);
            border: 1px solid rgba(24, 32, 51, 0.08);
            box-shadow: 0 12px 34px rgba(24, 32, 51, 0.06);
        }

        .mirra-card-label {
            color: var(--mirra-soft-ink);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .mirra-card-value {
            font-family: "Space Grotesk", sans-serif;
            font-size: 1.9rem;
            font-weight: 700;
            margin-top: 0.3rem;
        }

        .mirra-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.42rem 0.8rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
        }

        .mirra-badge.low {
            background: rgba(31, 122, 82, 0.12);
            color: var(--mirra-success);
        }

        .mirra-badge.moderate {
            background: rgba(183, 109, 26, 0.14);
            color: var(--mirra-warn);
        }

        .mirra-badge.critical {
            background: rgba(168, 46, 42, 0.14);
            color: var(--mirra-danger);
        }

        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.64);
            border: 1px solid rgba(24, 32, 51, 0.08);
            padding: 0.9rem 1rem;
            border-radius: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <section class="mirra-hero">
            <div class="mirra-wordmark">MIRRA</div>
            <p>The first black-box bias auditor that tests any AI system by probing its decisions, not its internals.</p>
            <div class="mirra-chip-row">
                <span class="mirra-chip">60-second audit loop</span>
                <span class="mirra-chip">Counterfactual probe engine</span>
                <span class="mirra-chip">Intersectional bias fingerprint</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(fingerprint: dict[str, Any]) -> None:
    cols = st.columns(3)
    parity_gaps = [value for key, value in fingerprint.items() if key.endswith("_parity_gap")]
    avg_gap = round(sum(parity_gaps) / max(1, len(parity_gaps)), 3)
    metrics = [
        ("Severity", f"{fingerprint['overall_bias_severity']}/100"),
        ("Avg parity gap", f"{avg_gap:.3f}"),
        ("Counterfactual consistency", f"{fingerprint['counterfactual_consistency_score']:.3f}"),
    ]

    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="mirra-card">
                    <div class="mirra-card-label">{label}</div>
                    <div class="mirra-card-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_severity_badge(fingerprint: dict[str, Any]) -> None:
    posture = fingerprint["bias_posture"]
    label = posture.upper()
    st.markdown(
        f'<span class="mirra-badge {posture}">Bias Posture: {label}</span>',
        unsafe_allow_html=True,
    )
