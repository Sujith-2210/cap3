"""Risk score from rules.yaml. Plain arithmetic, so the same findings ALWAYS give the same score."""

ALWAYS_HIGH = ["allergy_contradiction", "high_risk_med_missing_in_ehr"]  # "always escalates" in rules.yaml
RECOMMENDATION = {"Low": "Approve", "Medium": "Needs Review", "High": "Urgent Attention"}


def translation_findings(confidence: dict, minimum: float) -> list[dict]:
    """One finding for every document whose translation confidence is below the minimum."""
    found = []
    for doc_type, value in confidence.items():
        if value is not None and value < minimum:
            found.append({"finding_type": "low_translation_confidence",
                          "description": f"{doc_type}: translation confidence {value:.2f} is below {minimum}",
                          "evidence": "translation_normalization_agent"})
    return found


def score_risk(findings: list[dict], service_line: str | None, rules: dict) -> dict:
    matrix = rules["risk_scoring_matrix"]
    weights, limits = matrix["weights"], matrix["thresholds"]

    types = sorted({f["finding_type"] for f in findings})  # each finding type counts once
    score = sum(weights.get(t, 0) for t in types)
    reasons = [f"{t}: +{weights.get(t, 0)}" for t in types]

    # guardrails that must never end in Low
    guardrails = [t for t in types if t in matrix["hitl_hard_guardrails"]]
    if "low_translation_confidence" in types:
        guardrails.append("translation_confidence_below_threshold")
    for line in ("pediatric", "obstetric", "oncology"):
        if line in (service_line or "").lower():
            guardrails.append(f"service_line_{line}")

    if score <= limits["low_max"]:
        level = "Low"
    elif score <= limits["medium_max"]:
        level = "Medium"
    else:
        level = "High"

    if any(t in ALWAYS_HIGH for t in types):
        level, score = "High", max(score, limits["medium_max"] + 1)
    elif guardrails and level == "Low":
        level, score = "Medium", max(score, limits["low_max"] + 1)
    reasons += [f"hard guardrail: {g}" for g in guardrails]

    return {
        "risk_score": score,
        "risk_level": level,
        "recommendation": RECOMMENDATION[level],
        "hard_guardrail_triggered": bool(guardrails) or any(t in ALWAYS_HIGH for t in types),
        "score_breakdown": {t: weights.get(t, 0) for t in types},
        "reasons": reasons or ["No issues found"],
    }
