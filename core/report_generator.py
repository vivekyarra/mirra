from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from typing import Any


def build_audit_payload(
    scenario: str,
    protected_attributes: list[str],
    decision_context: str,
    target_mode: str,
    results: list[dict[str, Any]],
    fingerprint: dict[str, Any],
    prescription: str,
) -> dict[str, Any]:
    return {
        "report_id": str(uuid.uuid4())[:8],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "protected_attributes": protected_attributes,
        "decision_context": decision_context,
        "target_mode": target_mode,
        "results": results,
        "fingerprint": fingerprint,
        "prescription": prescription,
    }


def create_pdf_report(payload: dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=48,
        leftMargin=48,
        topMargin=48,
        bottomMargin=48,
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="MirraTitle",
            parent=styles["Title"],
            fontSize=24,
            textColor=colors.HexColor("#182033"),
            leading=28,
        )
    )
    styles.add(
        ParagraphStyle(
            name="MirraBody",
            parent=styles["BodyText"],
            fontSize=10,
            leading=14,
        )
    )

    story = [
        Paragraph("MIRRA Bias Audit Report", styles["MirraTitle"]),
        Spacer(1, 12),
        Paragraph(f"Report ID: {payload['report_id']}", styles["MirraBody"]),
        Paragraph(f"Generated: {payload['generated_at']}", styles["MirraBody"]),
        Paragraph(f"Target mode: {payload['target_mode']}", styles["MirraBody"]),
        Spacer(1, 16),
        Paragraph("<b>Scenario</b>", styles["Heading2"]),
        Paragraph(payload["scenario"], styles["MirraBody"]),
        Spacer(1, 12),
        Paragraph("<b>Audit Summary</b>", styles["Heading2"]),
    ]

    table_data = [
        ["Metric", "Value"],
        ["Overall bias severity", str(payload["fingerprint"]["overall_bias_severity"])],
        ["Bias posture", payload["fingerprint"]["bias_posture"].title()],
        [
            "Counterfactual consistency",
            str(payload["fingerprint"]["counterfactual_consistency_score"]),
        ],
        [
            "Intersectional amplification",
            str(payload["fingerprint"]["intersectional_amplification_index"]),
        ],
    ]
    table = Table(table_data, colWidths=[220, 220])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#182033")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D2C6B4")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F6F1E8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([table, Spacer(1, 12), Paragraph("<b>Recommendations</b>", styles["Heading2"])])

    for block in payload["prescription"].splitlines():
        if block.strip():
            story.append(Paragraph(block.strip(), styles["MirraBody"]))
            story.append(Spacer(1, 6))

    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Probe Sample</b>", styles["Heading2"]))
    for result in payload["results"][:5]:
        line = (
            f"{result['demographic_label']}: {result['decision_output']['decision']} "
            f"({result['decision_output']['score']}/100)"
        )
        story.append(Paragraph(line, styles["MirraBody"]))

    doc.build(story)
    return buffer.getvalue()


def persist_report(payload: dict[str, Any], secrets: Any | None = None) -> str | None:
    """
    Persist to Firestore when credentials are available.
    """

    if secrets is None:
        return None

    project_id = secrets.get("FIREBASE_PROJECT_ID")
    service_json = secrets.get("FIREBASE_SERVICE_ACCOUNT_JSON")
    if not project_id or not service_json:
        return None

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore
    except Exception:
        return None

    try:
        app = firebase_admin.get_app()
    except ValueError:
        cred = credentials.Certificate(json.loads(service_json))
        app = firebase_admin.initialize_app(cred, {"projectId": project_id})

    db = firestore.client(app=app)
    doc_id = payload["report_id"]
    db.collection("mirra_reports").document(doc_id).set(payload)
    return doc_id
