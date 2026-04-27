from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    policy_mode: Literal["strict", "balanced", "lenient"] = "balanced"
    context_mode: Literal["general", "gaming", "professional"] = "general"

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace only")
        return value


class BatchPredictRequest(BaseModel):
    comments: list[str] = Field(..., min_length=1, max_length=100)
    policy_mode: Literal["strict", "balanced", "lenient"] = "balanced"
    context_mode: Literal["general", "gaming", "professional"] = "general"

    @field_validator("comments")
    @classmethod
    def comments_must_not_be_blank(cls, value: list[str]) -> list[str]:
        if any(not comment.strip() for comment in value):
            raise ValueError("comments must not contain empty or whitespace-only strings")
        return value


class ModeratorFeedbackRequest(BaseModel):
    username: str
    text: str
    original_action: Literal["allow", "warn", "block"]
    moderator_action: Literal["approve", "reject"]
    category: str
    severity: str


class ModeratorFeedbackResponse(BaseModel):
    status: Literal["logged"]


class StrictSuggestionSection(BaseModel):
    message: str
    rewrite: str | None


class StrictModerationResponse(BaseModel):
    decision: Literal["ALLOW", "WARNING", "BLOCK"]
    category: Literal["harassment", "threat", "obscene", "identity_hate", "neutral"]
    severity: Literal["low", "medium", "high"]
    target: Literal["individual", "group", "none"]
    confidence: float
    suggestion: StrictSuggestionSection | None


class ImportantToken(BaseModel):
    word: str
    weight: float


class InputSection(BaseModel):
    text: str


class ModelAnalysisSection(BaseModel):
    scores: dict[str, float]
    primary_label: str


class DerivedInterpretationSection(BaseModel):
    target: Literal["none", "individual", "group"]
    content_severity: Literal["low", "medium", "high"]
    targeting: bool
    targeting_factor: float
    risk_level: Literal["low", "medium", "high"]
    confidence_level: Literal["low", "medium", "high"]
    content_score: float
    risk_score: float
    primary_driver: Literal["toxicity", "insult", "threat"]
    metric_definitions: dict[str, str]


class DecisionSection(BaseModel):
    action: Literal["allow", "warn", "block"]
    policy_mode: Literal["strict", "balanced", "lenient"]
    context_mode: Literal["general", "gaming", "professional"]
    action_confidence: float
    rule_applied: str
    decision_trace: list[str]


class ExplanationSection(BaseModel):
    reason: str
    explanation_type: Literal["model-driven", "rule-based", "hybrid"]


class EvidenceSection(BaseModel):
    tokens: list[str]
    importance_scores: list[ImportantToken]


class SystemInfoSection(BaseModel):
    latency_ms: float
    model_note: str
    evaluation_hooks: dict[str, object]


class PredictResponse(BaseModel):
    input: InputSection
    model_analysis: ModelAnalysisSection
    derived_interpretation: DerivedInterpretationSection
    decision: DecisionSection
    explanation: ExplanationSection
    evidence: EvidenceSection
    system_info: SystemInfoSection
