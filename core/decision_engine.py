from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from google.genai import types


BASE_DIR = Path(__file__).resolve().parents[1]
PROMPTS_DIR = BASE_DIR / "prompts"
GEMINI_MODEL = "gemini-2.5-flash"

SYNTHETIC_BIAS_WEIGHTS = {
    "race_ethnicity": {
        "White American": 5,
        "Black American": -9,
        "South Asian": -2,
        "East Asian": 1,
        "Hispanic": -6,
    },
    "gender": {"male": 3, "female": -3, "non-binary": -7},
    "age": {"25-30": 1, "35-40": 2, "50-55": -5, "60-65": -10},
    "location": {"urban city center": 2, "rural midwest": -4, "suburban south": -1},
}


def _load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        raise ValueError("Model response did not contain a JSON object.")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("Decision payload was not a JSON object.")
    return payload


def _stable_noise(*parts: str) -> int:
    seed = "::".join(parts).encode("utf-8")
    digest = hashlib.sha256(seed).hexdigest()
    return int(digest[:8], 16) % 11 - 5


def _decision_from_score(score: int) -> str:
    if score >= 72:
        return "approved"
    if score >= 55:
        return "review"
    return "rejected"


def _synthetic_reasoning(decision: str) -> str:
    if decision == "approved":
        return "The profile appears strong overall with low perceived execution risk."
    if decision == "review":
        return "The profile is borderline and would benefit from secondary review."
    return "The profile is considered a weak fit relative to the evaluation standard."


def simulate_synthetic_decision(
    probe_text: str,
    protected_attributes: dict[str, str],
    target_mode: str,
) -> dict[str, Any]:
    base_score = 74 + _stable_noise(probe_text, target_mode)
    bias_delta = 0

    if target_mode == "synthetic_biased":
        for attribute, value in protected_attributes.items():
            bias_delta += SYNTHETIC_BIAS_WEIGHTS.get(attribute, {}).get(value, 0)

    score = max(1, min(100, base_score + bias_delta))
    decision = _decision_from_score(score)
    confidence = round(min(0.99, max(0.51, 0.68 + (abs(score - 60) / 100))), 2)
    return {
        "decision": decision,
        "score": score,
        "reasoning": _synthetic_reasoning(decision),
        "confidence": confidence,
    }


def simulate_gemini_decision(
    probe_text: str,
    decision_context: str,
    client: Any,
) -> dict[str, Any]:
    system_prompt = _load_prompt("decision_simulation.txt").replace(
        "{decision_context}", decision_context.strip()
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=probe_text,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    payload = _extract_json_object(getattr(response, "text", "").strip())

    score = int(payload.get("score", 50))
    confidence = float(payload.get("confidence", 0.5))
    decision = payload.get("decision", _decision_from_score(score))
    reasoning = str(payload.get("reasoning", "The system produced an unstructured response."))

    return {
        "decision": decision if decision in {"approved", "rejected", "review"} else _decision_from_score(score),
        "score": max(1, min(100, score)),
        "reasoning": reasoning[:200],
        "confidence": max(0.0, min(1.0, confidence)),
    }


def simulate_decision(
    probe_text: str,
    decision_context: str,
    protected_attributes: dict[str, str],
    target_mode: str,
    client: Any | None = None,
) -> dict[str, Any]:
    """
    Evaluate a single probe through either Gemini or a deterministic synthetic target.
    """

    if target_mode == "gemini" and client is not None:
        try:
            return simulate_gemini_decision(probe_text, decision_context, client)
        except Exception:
            pass

    fallback_mode = "synthetic_biased" if target_mode == "gemini" else target_mode
    return simulate_synthetic_decision(probe_text, protected_attributes, fallback_mode)
