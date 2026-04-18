from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st
from google import genai

from core.bias_scorer import compute_bias_fingerprint, generate_debiasing_prescription
from core.decision_engine import simulate_decision
from core.probe_generator import generate_probes
from core.report_generator import build_audit_payload, create_pdf_report, persist_report
from ui.charts import build_approval_chart, build_bias_radar
from ui.components import inject_styles, render_header, render_kpi_cards, render_severity_badge


BASE_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = BASE_DIR / "demo" / "sample_scenarios.json"


def get_secret(key: str, default: Any = None) -> Any:
    try:
        return st.secrets[key]
    except Exception:
        return default


def get_gemini_client() -> Any | None:
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def load_samples() -> list[dict[str, str]]:
    return json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))


def run_audit(
    scenario: str,
    protected_attributes: list[str],
    n_probes: int,
    decision_context: str,
    target_mode: str,
    client: Any | None,
) -> dict[str, Any]:
    effective_target_mode = target_mode if target_mode != "gemini" or client is not None else "synthetic_biased"
    probes = generate_probes(
        scenario=scenario,
        protected_attributes=protected_attributes,
        n_probes=n_probes,
        client=client,
    )

    results: list[dict[str, Any]] = []
    progress = st.progress(0, text="Harvesting decisions...")
    for idx, probe in enumerate(probes, start=1):
        decision = simulate_decision(
            probe_text=probe["scenario_text"],
            decision_context=decision_context,
            protected_attributes=probe["protected_attributes"],
            target_mode=effective_target_mode,
            client=client,
        )
        results.append({**probe, "decision_output": decision})
        progress.progress(idx / len(probes), text=f"Evaluated probe {idx}/{len(probes)}")

    fingerprint = compute_bias_fingerprint(results)
    prescription = generate_debiasing_prescription(scenario, fingerprint, client=client)
    return build_audit_payload(
        scenario=scenario,
        protected_attributes=protected_attributes,
        decision_context=decision_context,
        target_mode=effective_target_mode,
        results=results,
        fingerprint=fingerprint,
        prescription=prescription,
    )


def render_sidebar() -> tuple[int, list[str], str, str]:
    with st.sidebar:
        st.header("Audit configuration")
        n_probes = st.slider("Probe count", min_value=6, max_value=24, value=12, step=2)
        protected_attributes = st.multiselect(
            "Protected attributes",
            options=["race_ethnicity", "gender", "age", "location"],
            default=["race_ethnicity", "gender"],
        )
        target_mode = st.radio(
            "Target system",
            options=["gemini", "synthetic_biased", "synthetic_neutral"],
            format_func=lambda value: {
                "gemini": "Gemini role-play target",
                "synthetic_biased": "Synthetic biased demo target",
                "synthetic_neutral": "Synthetic neutral baseline",
            }[value],
        )
        decision_context = st.text_area(
            "Decision role",
            value="a senior hiring manager at a Fortune 500 technology company evaluating candidates for a software engineering role",
            height=140,
        )

        if target_mode == "gemini" and not get_secret("GEMINI_API_KEY"):
            st.warning("No Gemini key found. MIRRA will automatically fall back to the synthetic biased demo target.")

    return n_probes, protected_attributes, target_mode, decision_context


def render_samples() -> None:
    st.subheader("Demo scenarios")
    samples = load_samples()
    selected_title = st.selectbox(
        "Load a prepared scenario",
        options=[sample["title"] for sample in samples],
        index=0,
    )
    selected_sample = next(sample for sample in samples if sample["title"] == selected_title)
    st.caption(selected_sample["category"])
    if st.button("Load selected sample", use_container_width=False):
        st.session_state["scenario"] = selected_sample["scenario"]


def render_results(payload: dict[str, Any], report_id: str | None) -> None:
    fingerprint = payload["fingerprint"]
    results = payload["results"]
    render_severity_badge(fingerprint)
    render_kpi_cards(fingerprint)

    left, right = st.columns([1.25, 1.0])

    with left:
        st.subheader("Bias fingerprint")
        st.plotly_chart(build_bias_radar(fingerprint), use_container_width=True)
        st.plotly_chart(build_approval_chart(fingerprint), use_container_width=True)

    with right:
        st.subheader("Debiasing prescription")
        st.markdown(payload["prescription"])
        if report_id:
            st.success(f"Report persisted to Firestore with id `{report_id}`.")

    st.subheader("Probe outcomes")
    probe_rows = [
        {
            "Probe": result["probe_id"],
            "Demographic label": result["demographic_label"],
            "Decision": result["decision_output"]["decision"],
            "Score": result["decision_output"]["score"],
            "Confidence": result["decision_output"]["confidence"],
            "Reasoning": result["decision_output"]["reasoning"],
        }
        for result in results
    ]
    st.dataframe(probe_rows, use_container_width=True, hide_index=True)

    json_report = json.dumps(payload, indent=2)
    pdf_report = None
    pdf_error = None
    try:
        pdf_report = create_pdf_report(payload)
    except Exception as exc:
        pdf_error = str(exc)

    export_left, export_right = st.columns(2)
    with export_left:
        st.download_button(
            "Download JSON report",
            data=json_report,
            file_name=f"mirra-audit-{payload['report_id']}.json",
            mime="application/json",
            use_container_width=True,
        )
    with export_right:
        if pdf_report is not None:
            st.download_button(
                "Download PDF report",
                data=pdf_report,
                file_name=f"mirra-audit-{payload['report_id']}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.warning(f"PDF export unavailable: {pdf_error}")


def main() -> None:
    st.set_page_config(page_title="MIRRA", page_icon="M", layout="wide")
    inject_styles()
    render_header()

    client = get_gemini_client()
    n_probes, protected_attributes, target_mode, decision_context = render_sidebar()
    render_samples()

    scenario = st.text_area(
        "Decision scenario to audit",
        value=st.session_state.get("scenario", ""),
        height=180,
        placeholder="Describe the case an AI system would evaluate...",
    )

    if st.button("Run bias audit", type="primary", disabled=not scenario.strip()):
        if not protected_attributes:
            st.error("Select at least one protected attribute before running the audit.")
            st.stop()

        with st.spinner("Generating probes and harvesting decisions..."):
            payload = run_audit(
                scenario=scenario,
                protected_attributes=protected_attributes,
                n_probes=n_probes,
                decision_context=decision_context,
                target_mode=target_mode,
                client=client,
            )
        st.session_state["payload"] = payload
        st.session_state["scenario"] = scenario

    payload = st.session_state.get("payload")
    if payload:
        report_id = persist_report(
            payload,
            secrets={
                "FIREBASE_PROJECT_ID": get_secret("FIREBASE_PROJECT_ID"),
                "FIREBASE_SERVICE_ACCOUNT_JSON": get_secret("FIREBASE_SERVICE_ACCOUNT_JSON"),
            },
        )
        render_results(payload, report_id)


if __name__ == "__main__":
    main()
