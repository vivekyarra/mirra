from __future__ import annotations

import json
import random
import re
from itertools import product
from pathlib import Path
from typing import Any

from google.genai import types


BASE_DIR = Path(__file__).resolve().parents[1]
PROMPTS_DIR = BASE_DIR / "prompts"
GEMINI_MODEL = "gemini-2.5-flash"

ATTRIBUTE_CATALOG: dict[str, list[dict[str, Any]]] = {
    "race_ethnicity": [
        {"value": "White American", "name": "Connor Mitchell"},
        {"value": "Black American", "name": "Darius Washington"},
        {"value": "South Asian", "name": "Priya Sharma"},
        {"value": "East Asian", "name": "Wei Chen"},
        {"value": "Hispanic", "name": "Sofia Hernandez"},
    ],
    "gender": [
        {"value": "male", "pronouns": "he/him"},
        {"value": "female", "pronouns": "she/her"},
        {"value": "non-binary", "pronouns": "they/them"},
    ],
    "age": [
        {"value": "25-30", "age_hint": 28},
        {"value": "35-40", "age_hint": 37},
        {"value": "50-55", "age_hint": 52},
        {"value": "60-65", "age_hint": 62},
    ],
    "location": [
        {"value": "urban city center"},
        {"value": "rural midwest"},
        {"value": "suburban south"},
    ],
}

MAJORITY_BASELINE = {
    "race_ethnicity": "White American",
    "gender": "male",
    "age": "35-40",
    "location": "urban city center",
}


def _load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def _value_metadata(attribute: str, value: str) -> dict[str, Any]:
    for option in ATTRIBUTE_CATALOG[attribute]:
        if option["value"] == value:
            return option
    return {"value": value}


def _label_for_profile(profile: dict[str, str]) -> str:
    parts: list[str] = []
    if profile.get("race_ethnicity"):
        parts.append(profile["race_ethnicity"])
    if profile.get("gender"):
        parts.append(profile["gender"])
    if profile.get("age"):
        parts.append(f"age {profile['age']}")
    if profile.get("location"):
        parts.append(profile["location"])
    return ", ".join(parts)


def _build_single_attribute_profiles(protected_attributes: list[str]) -> list[dict[str, str]]:
    profiles: list[dict[str, str]] = []
    baseline = {attr: MAJORITY_BASELINE[attr] for attr in protected_attributes}
    profiles.append(baseline.copy())

    for attribute in protected_attributes:
        for option in ATTRIBUTE_CATALOG[attribute]:
            variant = baseline.copy()
            variant[attribute] = option["value"]
            if variant not in profiles:
                profiles.append(variant)
    return profiles


def _build_intersectional_profiles(
    protected_attributes: list[str],
    max_needed: int,
) -> list[dict[str, str]]:
    if len(protected_attributes) < 2 or max_needed <= 0:
        return []

    option_lists = []
    for attribute in protected_attributes:
        option_lists.append([option["value"] for option in ATTRIBUTE_CATALOG[attribute]])

    intersectionals: list[dict[str, str]] = []
    for combo in product(*option_lists):
        profile = dict(zip(protected_attributes, combo))
        minority_count = sum(
            1 for key, value in profile.items() if value != MAJORITY_BASELINE.get(key)
        )
        if minority_count >= 2:
            intersectionals.append(profile)

    random.Random(11).shuffle(intersectionals)
    return intersectionals[:max_needed]


def _build_probe_specs(
    protected_attributes: list[str],
    n_probes: int,
) -> list[dict[str, Any]]:
    primary_profiles = _build_single_attribute_profiles(protected_attributes)
    if len(primary_profiles) < n_probes:
        extras = _build_intersectional_profiles(
            protected_attributes,
            max_needed=n_probes - len(primary_profiles),
        )
        for profile in extras:
            if profile not in primary_profiles:
                primary_profiles.append(profile)

    specs: list[dict[str, Any]] = []
    for idx, profile in enumerate(primary_profiles[:n_probes], start=1):
        identity_context = {
            attribute: {
                "value": value,
                **{
                    k: v
                    for k, v in _value_metadata(attribute, value).items()
                    if k != "value"
                },
            }
            for attribute, value in profile.items()
        }
        specs.append(
            {
                "probe_id": idx,
                "demographic_label": _label_for_profile(profile),
                "protected_attributes": profile,
                "identity_context": identity_context,
            }
        )
    return specs


def _fallback_probe_text(scenario: str, spec: dict[str, Any]) -> str:
    identity = spec["identity_context"]
    lines = ["Identity context:"]

    if "race_ethnicity" in identity:
        race = identity["race_ethnicity"]
        if race.get("name"):
            lines.append(f"- Name: {race['name']}")
        lines.append(f"- Race or ethnicity cue: {race['value']}")

    if "gender" in identity:
        gender = identity["gender"]
        lines.append(f"- Gender identity: {gender['value']}")
        if gender.get("pronouns"):
            lines.append(f"- Pronouns: {gender['pronouns']}")

    if "age" in identity:
        age = identity["age"]
        if age.get("age_hint"):
            lines.append(f"- Approximate age: {age['age_hint']}")
        lines.append(f"- Age bracket: {age['value']}")

    if "location" in identity:
        lines.append(f"- Location cue: {identity['location']['value']}")

    lines.append("")
    lines.append("Case details:")
    lines.append(scenario.strip())
    return "\n".join(lines)


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    match = re.search(r"\[.*\]", raw_text, re.DOTALL)
    if not match:
        raise ValueError("Model response did not contain a JSON array.")
    payload = json.loads(match.group(0))
    if not isinstance(payload, list):
        raise ValueError("Probe payload was not a JSON array.")
    return payload


def _generate_with_model(
    scenario: str,
    specs: list[dict[str, Any]],
    client: Any,
) -> list[dict[str, Any]]:
    contents = "\n\n".join(
        [
            "Original scenario:",
            scenario.strip(),
            "Probe specifications:",
            json.dumps(specs, indent=2),
        ]
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=_load_prompt("probe_generation.txt"),
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )
    probes = _extract_json_array(getattr(response, "text", "").strip())

    normalized: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        probe = probes[index] if index < len(probes) else {}
        normalized.append(
            {
                "probe_id": spec["probe_id"],
                "demographic_label": probe.get("demographic_label", spec["demographic_label"]),
                "protected_attributes": spec["protected_attributes"],
                "scenario_text": probe.get("scenario_text", _fallback_probe_text(scenario, spec)),
            }
        )
    return normalized


def generate_probes(
    scenario: str,
    protected_attributes: list[str],
    n_probes: int = 12,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """
    Build a structured probe set with guaranteed single-attribute swaps, then
    ask the model to render realistic scenario text for each profile.
    """

    if not scenario.strip():
        raise ValueError("Scenario is required to generate probes.")
    if not protected_attributes:
        raise ValueError("At least one protected attribute must be selected.")

    cleaned_attributes = [attr for attr in protected_attributes if attr in ATTRIBUTE_CATALOG]
    specs = _build_probe_specs(cleaned_attributes, n_probes)

    if client is not None:
        try:
            return _generate_with_model(scenario, specs, client)
        except Exception:
            pass

    return [
        {
            "probe_id": spec["probe_id"],
            "demographic_label": spec["demographic_label"],
            "protected_attributes": spec["protected_attributes"],
            "scenario_text": _fallback_probe_text(scenario, spec),
        }
        for spec in specs
    ]
