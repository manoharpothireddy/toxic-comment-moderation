from __future__ import annotations

from api.reasoning import decision_reasoning, model_only_action
from api.safety import SafetyMatch


def moderation_action(labels: dict[str, float]) -> str:
    return model_only_action(labels)


def moderation_decision(
    labels: dict[str, float],
    uncertainty_score: float,
    safety_match: SafetyMatch | None = None,
    text_tokens: list[str] | None = None,
    policy_mode: str = "balanced",
    context_mode: str = "general",
) -> dict[str, object]:
    return decision_reasoning(
        labels,
        uncertainty_score,
        safety_override=bool(safety_match and safety_match.matched),
        safety_reason=safety_match.reason if safety_match else None,
        evidence=safety_match.evidence if safety_match else None,
        text_tokens=text_tokens,
        policy_mode=policy_mode,
        context_mode=context_mode,
    )
