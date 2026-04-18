# MIRRA

MIRRA is a black-box AI bias auditor. It generates counterfactual probes, sends them through a target decision-maker, and measures how much the decision shifts when identity signals change while material facts stay fixed.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Secrets

Create `.streamlit/secrets.toml` if you want Gemini and Firestore enabled:

```toml
GEMINI_API_KEY = "your-gemini-api-key"

FIREBASE_PROJECT_ID = "your-project-id"
FIREBASE_SERVICE_ACCOUNT_JSON = """
{ ... raw service account json ... }
"""
```

If `GEMINI_API_KEY` is missing, MIRRA still runs using a deterministic synthetic target so the demo remains usable offline.

MIRRA uses Google's current `google-genai` SDK for Gemini calls.

## Notes

- The built-in synthetic target is intentionally biased for demo purposes.
- To connect a real black-box system, replace the call inside `core/decision_engine.py` while preserving the response schema.
