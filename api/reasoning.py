from __future__ import annotations

import math


UNCERTAINTY_REVIEW_THRESHOLD = 0.72
INDIVIDUAL_TARGET_TERMS = {
    "you",
    "your",
    "yours",
    "yourself",
    "u",
    "ur",
    "him",
    "her",
    "he",
    "she",
}
GROUP_TARGET_TERMS = {
    "they",
    "them",
    "their",
    "people",
    "community",
    "group",
    "race",
    "religion",
    "women",
    "men",
    "immigrants",
    "muslims",
    "jews",
    "christians",
}

POLICY_THRESHOLDS = {
    "strict": {"threat_block": 0.5, "content_block": 0.8, "warn": 0.5, "soft_warn": 0.3},
    "balanced": {"threat_block": 0.6, "content_block": 0.85, "warn": 0.6, "soft_warn": 0.4},
    "lenient": {"threat_block": 0.7, "content_block": 0.9, "warn": 0.7, "soft_warn": 0.5},
}
CONTEXT_THRESHOLD_ADJUSTMENTS = {
    "general": {"threat_block": 0.0, "content_block": 0.0, "warn": 0.0, "soft_warn": 0.0},
    "gaming": {"threat_block": -0.05, "content_block": 0.05, "warn": 0.08, "soft_warn": 0.08},
    "professional": {"threat_block": -0.05, "content_block": -0.05, "warn": -0.08, "soft_warn": -0.08},
}


def adjusted_thresholds(policy_mode: str, context_mode: str = "general") -> dict[str, float]:
    policy_mode = policy_mode if policy_mode in POLICY_THRESHOLDS else "balanced"
    context_mode = context_mode if context_mode in CONTEXT_THRESHOLD_ADJUSTMENTS else "general"
    base = POLICY_THRESHOLDS[policy_mode]
    adjustments = CONTEXT_THRESHOLD_ADJUSTMENTS[context_mode]
    return {
        name: round(float(min(max(value + adjustments[name], 0.05), 0.99)), 6)
        for name, value in base.items()
    }


def probability_confidence(score: float) -> str:
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def confidence_profile(labels: dict[str, float]) -> dict[str, str]:
    return {label: probability_confidence(score) for label, score in labels.items()}


def detect_target(evidence: list[str] | None = None, text_tokens: list[str] | None = None) -> str:
    tokens = {token.lower() for token in (evidence or [])}
    tokens.update(token.lower() for token in (text_tokens or []))
    if tokens & INDIVIDUAL_TARGET_TERMS:
        return "individual"
    if tokens & GROUP_TARGET_TERMS:
        return "group"
    return "none"


def is_directed_at_person(evidence: list[str] | None = None, text_tokens: list[str] | None = None) -> bool:
    return detect_target(evidence, text_tokens) in {"individual", "group"}


def content_score(labels: dict[str, float]) -> float:
    return round(float(max(labels.get("toxic", 0.0), labels.get("insult", 0.0), labels.get("obscene", 0.0))), 6)


def risk_score(labels: dict[str, float], target: str, safety_override: bool = False) -> float:
    if safety_override:
        return 1.5

    targeting_factor = 1.5 if target == "individual" else 1.0
    return round(float(content_score(labels) * targeting_factor), 6)


def action_confidence(action: str, risk: float, uncertainty: float, override: bool = False) -> float:
    if override:
        return 0.99
    base = {
        "allow": 1.0 - risk,
        "soft_warn": 0.55 + abs(risk - 0.45),
        "warn": 0.60 + abs(risk - 0.65),
        "block": 0.70 + min(risk, 0.3),
    }.get(action, 0.5)
    calibrated = 0.75 * base + 0.25 * (1.0 - uncertainty)
    return round(float(min(max(calibrated, 0.0), 0.99)), 6)


def severity_level(score: float) -> str:
    if score > 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def primary_driver(labels: dict[str, float]) -> str:
    candidates = {
        "toxicity": labels.get("toxic", 0.0),
        "insult": labels.get("insult", 0.0),
        "threat": labels.get("threat", 0.0),
    }
    return max(candidates.items(), key=lambda item: item[1])[0]


def uncertainty_score(labels: dict[str, float]) -> float:
    """Mean normalized Bernoulli entropy across multi-label outputs."""
    if not labels:
        return 0.0

    entropy_sum = 0.0
    for score in labels.values():
        p = min(max(float(score), 1e-7), 1.0 - 1e-7)
        entropy_sum += -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    return round(entropy_sum / len(labels), 6)


def decision_reasoning(
    labels: dict[str, float],
    uncertainty: float,
    safety_override: bool = False,
    safety_reason: str | None = None,
    evidence: list[str] | None = None,
    text_tokens: list[str] | None = None,
    policy_mode: str = "balanced",
    context_mode: str = "general",
) -> dict[str, object]:
    toxic = labels.get("toxic", 0.0)
    insult = labels.get("insult", 0.0)
    threat = labels.get("threat", 0.0)
    evidence = evidence or []
    policy_mode = policy_mode if policy_mode in POLICY_THRESHOLDS else "balanced"
    context_mode = context_mode if context_mode in CONTEXT_THRESHOLD_ADJUSTMENTS else "general"
    thresholds = adjusted_thresholds(policy_mode, context_mode)
    target = detect_target(evidence, text_tokens)
    directed = target != "none"
    c_score = content_score(labels)
    r_score = risk_score(labels, target, safety_override)
    content_level = severity_level(c_score)
    risk_level = severity_level(r_score)
    driver = primary_driver(labels)
    trace = [
        f"toxicity detected: {toxic:.2f}",
        f"primary driver: {driver}",
        f"target identified: {target}",
        f"content severity: {content_level}",
        f"risk level: {risk_level}",
        f"policy mode: {policy_mode}",
        f"context mode: {context_mode}",
        "threshold comparison applied",
    ]

    if safety_override:
        evidence_text = f" Evidence: {', '.join(evidence)}." if evidence else ""
        action = "block"
        trace.append("safety override triggered")
        trace.append("final action: block")
        return {
            "action": action,
            "severity": "critical",
            "reason": f"{safety_reason or 'High-risk phrase detected.'}{evidence_text}",
            "flag": "safety_override",
            "override": True,
            "evidence": evidence,
            "model_only_action": model_only_action(labels, policy_mode, context_mode),
            "directed_at_person": directed,
            "target": target,
            "content_score": c_score,
            "risk_score": r_score,
            "confidence_level": probability_confidence(c_score),
            "action_confidence": action_confidence(action, r_score, uncertainty, override=True),
            "policy_mode": policy_mode,
            "context_mode": context_mode,
            "decision_trace": trace,
            "primary_driver": driver,
            "content_severity": content_level,
            "risk_level": risk_level,
        }

    uncertainty_flag = "uncertain" if uncertainty > UNCERTAINTY_REVIEW_THRESHOLD else "confident"

    if threat > thresholds["threat_block"]:
        action = "block"
        trace.append(f"threat {threat:.2f} > {thresholds['threat_block']:.2f}")
        trace.append("final action: block")
        return {
            "action": action,
            "severity": "critical",
            "reason": f"High threat probability ({threat:.2f}) exceeds {policy_mode} policy threshold.",
            "flag": uncertainty_flag,
            "override": False,
            "evidence": evidence,
            "model_only_action": model_only_action(labels, policy_mode, context_mode),
            "directed_at_person": directed,
            "target": target,
            "content_score": c_score,
            "risk_score": r_score,
            "confidence_level": probability_confidence(c_score),
            "action_confidence": action_confidence(action, r_score, uncertainty),
            "policy_mode": policy_mode,
            "context_mode": context_mode,
            "decision_trace": trace,
            "primary_driver": driver,
            "content_severity": content_level,
            "risk_level": risk_level,
        }

    if c_score > thresholds["content_block"] and directed:
        target_phrase = f"target={target}"
        action = "block"
        trace.append(f"content_score {c_score:.2f} > {thresholds['content_block']:.2f}")
        trace.append("targeting is true")
        trace.append("final action: block")
        return {
            "action": action,
            "severity": "critical",
            "reason": f"High content severity ({c_score:.2f}) with {target_phrase}.",
            "flag": uncertainty_flag,
            "override": False,
            "evidence": evidence,
            "model_only_action": model_only_action(labels, policy_mode, context_mode),
            "directed_at_person": directed,
            "target": target,
            "content_score": c_score,
            "risk_score": r_score,
            "confidence_level": probability_confidence(c_score),
            "action_confidence": action_confidence(action, r_score, uncertainty),
            "policy_mode": policy_mode,
            "context_mode": context_mode,
            "decision_trace": trace,
            "primary_driver": driver,
            "content_severity": content_level,
            "risk_level": risk_level,
        }

    if c_score > thresholds["warn"]:
        target_phrase = f"target={target}"
        action = "warn"
        trace.append(f"content_score {c_score:.2f} > {thresholds['warn']:.2f}")
        trace.append("final action: warn")
        return {
            "action": action,
            "severity": "high" if directed else "medium",
            "reason": f"Moderate-to-high content severity ({c_score:.2f}) with {target_phrase}.",
            "flag": uncertainty_flag,
            "override": False,
            "evidence": evidence,
            "model_only_action": model_only_action(labels, policy_mode, context_mode),
            "directed_at_person": directed,
            "target": target,
            "content_score": c_score,
            "risk_score": r_score,
            "confidence_level": probability_confidence(c_score),
            "action_confidence": action_confidence(action, r_score, uncertainty),
            "policy_mode": policy_mode,
            "context_mode": context_mode,
            "decision_trace": trace,
            "primary_driver": driver,
            "content_severity": content_level,
            "risk_level": risk_level,
        }

    if c_score > thresholds["soft_warn"]:
        target_phrase = f"target={target}"
        action = "warn"
        trace.append(f"content_score {c_score:.2f} > {thresholds['soft_warn']:.2f}")
        trace.append("final action: warn")
        return {
            "action": action,
            "severity": "medium",
            "reason": f"Low-to-moderate content severity ({c_score:.2f}) with {target_phrase}.",
            "flag": uncertainty_flag,
            "override": False,
            "evidence": evidence,
            "model_only_action": model_only_action(labels, policy_mode, context_mode),
            "directed_at_person": directed,
            "target": target,
            "content_score": c_score,
            "risk_score": r_score,
            "confidence_level": probability_confidence(c_score),
            "action_confidence": action_confidence(action, r_score, uncertainty),
            "policy_mode": policy_mode,
            "context_mode": context_mode,
            "decision_trace": trace,
            "primary_driver": driver,
            "content_severity": content_level,
            "risk_level": risk_level,
        }

    top_label, top_score = max(labels.items(), key=lambda item: item[1])
    action = "allow"
    trace.append("no decision threshold crossed")
    trace.append("final action: allow")
    return {
        "action": action,
        "severity": "low",
        "reason": f"No {policy_mode} policy threshold crossed in {context_mode} context; highest signal is {top_label} ({top_score:.2f}), target={target}.",
        "flag": uncertainty_flag,
        "override": False,
        "evidence": evidence,
        "model_only_action": model_only_action(labels, policy_mode, context_mode),
        "directed_at_person": directed,
        "target": target,
        "content_score": c_score,
        "risk_score": r_score,
        "confidence_level": probability_confidence(c_score),
        "action_confidence": action_confidence(action, r_score, uncertainty),
        "policy_mode": policy_mode,
        "context_mode": context_mode,
        "decision_trace": trace,
        "primary_driver": driver,
        "content_severity": content_level,
        "risk_level": risk_level,
    }


def model_only_action(
    labels: dict[str, float],
    policy_mode: str = "balanced",
    context_mode: str = "general",
) -> str:
    policy_mode = policy_mode if policy_mode in POLICY_THRESHOLDS else "balanced"
    thresholds = adjusted_thresholds(policy_mode, context_mode)
    threat = labels.get("threat", 0.0)
    toxic = labels.get("toxic", 0.0)
    insult = labels.get("insult", 0.0)
    c_score = content_score(labels)
    if threat > thresholds["threat_block"] or c_score > thresholds["content_block"]:
        return "block"
    if c_score > thresholds["warn"]:
        return "warn"
    if c_score > thresholds["soft_warn"]:
        return "warn"
    return "allow"
