from __future__ import annotations

import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.decision import moderation_decision
from api.inference import ToxicCommentModerationEngine
from api.intent import IntentSignal, analyze_structural_intent
from api.schemas import (
    BatchPredictRequest,
    ModeratorFeedbackRequest,
    ModeratorFeedbackResponse,
    PredictRequest,
    PredictResponse,
    StrictModerationResponse,
)
from api.reasoning import uncertainty_score
from api.safety import detect_safety_override
from utils.config import LOG_DIR, METADATA_PATH
from utils.logging import JsonlModerationLogger
from utils.text import tokenize_text


moderation_engine = ToxicCommentModerationEngine()
moderation_logger = JsonlModerationLogger()
model_ready = False
startup_error: str | None = None
STATIC_DIR = Path(__file__).resolve().parent / "static"
SYSTEM_NAME = "Real-Time Toxic Comment Moderation System with Attention-Based Modeling and Safety Override"
MODEL_NOTE = "Moderation model performs better on frequent toxicity labels than rare labels such as threat and identity_hate."
METRIC_DEFINITIONS = {
    "content_score": "max(toxic, insult, obscene)",
    "targeting": "true when target is individual or group",
    "targeting_factor": "1.5 if target is individual else 1.0",
    "risk_score": "content_score * targeting_factor",
    "severity_levels": "low < 0.4, medium 0.4-0.7, high > 0.7",
    "context_modes": "gaming is more tolerant of casual toxicity; professional is more sensitive; general is neutral",
}
FEEDBACK_LOG_PATH = LOG_DIR / "moderator_feedback.jsonl"
feedback_log_lock = threading.Lock()


def severity_from_content_score(score: float) -> str:
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def risk_level_from_score(score: float) -> str:
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def rule_applied(decision: dict[str, object]) -> str:
    if bool(decision["override"]):
        return "Safety override matched a high-risk phrase; block takes priority over model probabilities."
    action = str(decision["action"])
    if action == "block":
        return "Policy block threshold was crossed by threat score or by content_score with targeting."
    if action == "warn":
        return "Policy warning threshold was crossed, but block threshold was not crossed."
    return "None (no policy triggered)"


def explanation_type(decision: dict[str, object]) -> str:
    if bool(decision["override"]):
        return "rule-based"
    return "model-driven"


def strict_decision_label(action: str) -> str:
    return {"allow": "ALLOW", "warn": "WARNING", "block": "BLOCK"}.get(action, "ALLOW")


_DECISION_PRIORITY = {"BLOCK": 2, "WARNING": 1, "ALLOW": 0}


def _promote_decision(a: str, b: str) -> str:
    """Return the higher-severity decision between two labels."""
    return a if _DECISION_PRIORITY.get(a, 0) >= _DECISION_PRIORITY.get(b, 0) else b


def strict_final_decision(response: PredictResponse, category: str, intent: IntentSignal | None = None) -> str:
    base = strict_decision_label(response.decision.action)
    risk_score = float(response.derived_interpretation.risk_score)

    if base == "BLOCK" or category == "threat" or risk_score >= 0.75:
        model_decision = "BLOCK"
    elif base == "WARNING":
        model_decision = "WARNING"
    else:
        model_decision = "ALLOW"

    # Structural intent always takes priority over the demo model's score
    if intent and intent.decision != "allow":
        intent_label = {"block": "BLOCK", "warn": "WARNING"}.get(intent.decision, "ALLOW")
        return _promote_decision(model_decision, intent_label)

    return model_decision


def strict_category(response: PredictResponse) -> str:
    scores = response.model_analysis.scores
    if bool(response.system_info.evaluation_hooks.get("safety_override")) or scores.get("threat", 0.0) >= 0.5:
        return "threat"
    if response.decision.action != "allow" and max(scores.get("toxic", 0.0), scores.get("insult", 0.0)) >= 0.45:
        return "harassment"
    if response.decision.action != "allow" and scores.get("obscene", 0.0) >= 0.45:
        return "obscene"
    if response.decision.action != "allow" and scores.get("identity_hate", 0.0) >= 0.45:
        return "identity_hate"
    if response.decision.action == "allow":
        return "neutral"
    return "harassment"


def strict_category_for_decision(response: PredictResponse, decision: str, base_category: str) -> str:
    if decision == "ALLOW":
        return "neutral"
    if base_category != "neutral":
        return base_category
    # If action is not ALLOW and no stronger class is present,
    # classify as harassment by policy intent.
    return "harassment"


def strict_decision_path(response: PredictResponse) -> str:
    final_action = strict_decision_label(response.decision.action)
    if bool(response.system_info.evaluation_hooks.get("safety_override")):
        return f"Rule Match → Safety Override → Final action: {final_action}"
    return f"Model signal → Policy evaluation → Final action: {final_action}"


def strict_primary_signal(response: PredictResponse, category: str) -> str:
    if category == "threat":
        return "harmful intent or threat language"
    if category == "obscene":
        return "obscene language"
    if category == "identity_hate":
        return "identity-targeted language"
    if category == "harassment":
        return "insult or degrading language"
    return "no harmful moderation signal"


def strict_summary(response: PredictResponse, category: str) -> str:
    action = response.decision.action
    target = response.derived_interpretation.target
    if action == "block":
        if category == "threat":
            return "Blocked because the comment contains harmful intent or threat-like language."
        return f"Blocked because high-severity {category} is directed at {target}."
    if action == "warn":
        if target == "none":
            return f"Warning because the comment contains {category} language without strong targeting."
        return f"Warning because the comment contains {category} language toward {target}."
    if target != "none":
        return f"Allowed because the comment refers to {target}, but no harmful intent was detected."
    return "Allowed because no harmful moderation signal crossed policy thresholds."


def strict_severity(decision: str, category: str) -> str:
    if decision == "BLOCK" or category == "threat":
        return "high"
    if decision == "WARNING":
        return "medium"
    return "low"


def strict_key_evidence(response: PredictResponse) -> list[str]:
    stopwords = {
        "i",
        "you",
        "u",
        "are",
        "am",
        "is",
        "will",
        "to",
        "the",
        "a",
        "an",
        "for",
        "this",
        "that",
        "it",
    }
    tokens = [token for token in response.evidence.tokens if token.lower() not in stopwords]
    if not tokens:
        tokens = [token.word for token in response.evidence.importance_scores if token.word.lower() not in stopwords]
    return tokens[:5]


def extract_dynamic_harmful_phrase(response: PredictResponse) -> str:
    text = response.input.text
    words = re.findall(r"[a-z0-9']+", text.lower())
    if not words:
        return "this statement"

    evidence = [re.sub(r"[^a-z0-9']", "", token.lower()) for token in strict_key_evidence(response)]
    evidence = [token for token in evidence if token]
    if not evidence:
        evidence = [
            re.sub(r"[^a-z0-9']", "", token.word.lower())
            for token in response.evidence.importance_scores[:5]
            if token.word
        ]
        evidence = [token for token in evidence if token]

    evidence_set = set(evidence)
    if not evidence_set:
        evidence_set = set(words[:2])

    target = response.derived_interpretation.target
    individual_refs = {"you", "your", "u", "yourself"}

    for window_size in (4, 3, 2):
        for i in range(0, len(words) - window_size + 1):
            window = words[i : i + window_size]
            has_evidence = any(word in evidence_set for word in window)
            if not has_evidence:
                continue
            if target == "individual" and any(word in individual_refs for word in window):
                return " ".join(window)
            return " ".join(window)

    for word in words:
        if word in evidence_set:
            return word
    return " ".join(words[: min(3, len(words))])


def strict_rewrite(response: PredictResponse) -> str:
    target = response.derived_interpretation.target
    category = strict_category(response)
    if category == "threat":
        return "I strongly disagree and want this discussion to remain safe."
    if target == "individual":
        return "I disagree with your perspective."
    if target == "group":
        return "I disagree with this view about that group."
    return "I disagree with this statement."


def strict_suggestion(
    response: PredictResponse,
    category: str,
    decision: str,
    intent: IntentSignal | None = None,
) -> dict[str, object] | None:
    if decision == "ALLOW":
        return None

    # Prefer the exact span captured by structural intent analysis
    if intent and intent.evidence_span:
        phrase = intent.evidence_span
    else:
        phrase = extract_dynamic_harmful_phrase(response)
    quoted_phrase = f"'{phrase}'"

    if decision == "BLOCK":
        return {
            "message": f"The phrase {quoted_phrase} is a direct attack on an individual and violates moderation rules.",
            "rewrite": strict_rewrite(response),
        }

    return {
        "message": f"The phrase {quoted_phrase} introduces a negative tone and may be interpreted as harassment.",
        "rewrite": "I strongly disagree with you." if response.derived_interpretation.target == "individual" else None,
    }


def to_strict_moderation_response(response: PredictResponse) -> StrictModerationResponse:
    intent: IntentSignal = response.system_info.evaluation_hooks.get("_intent_signal") or IntentSignal()
    base_category = strict_category(response)
    decision = strict_final_decision(response, base_category, intent)
    category = strict_category_for_decision(response, decision, base_category)
    suggestion = strict_suggestion(response, category, decision, intent)
    return StrictModerationResponse(
        decision=decision,
        category=category,
        severity=strict_severity(decision, category),
        target=response.derived_interpretation.target,
        confidence=round(float(response.decision.action_confidence), 4),
        suggestion=suggestion,
    )


@asynccontextmanager
def _ensure_artifacts() -> None:
    """Auto-generate demo artifacts if they are missing (e.g. first deploy)."""
    from utils.config import METADATA_PATH, MODEL_PATH, TOKENIZER_PATH

    if not (MODEL_PATH.exists() and TOKENIZER_PATH.exists() and METADATA_PATH.exists()):
        import subprocess
        import sys

        subprocess.run(
            [sys.executable, "model/create_demo_artifacts.py"],
            check=True,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_ready, startup_error
    try:
        _ensure_artifacts()
        moderation_engine.load()
        if os.getenv("SKIP_WARMUP", "0") != "1":
            moderation_engine.warm_up()
        model_ready = True
    except Exception as exc:  # startup must stay alive on free-tier cold deploys
        startup_error = str(exc)
        model_ready = False
    yield


app = FastAPI(
    title=SYSTEM_NAME,
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root() -> dict[str, object]:
    return {
        "service": SYSTEM_NAME,
        "status": "ok" if model_ready else "degraded",
        "model_ready": model_ready,
        "endpoints": {
            "ui": "/ui",
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict_batch",
            "docs": "/docs",
        },
        "example_request": {
            "method": "POST",
            "path": "/predict",
            "body": {"text": "You are an idiot and nobody wants you here."},
        },
    }


def ensure_model_ready() -> None:
    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model artifacts are not loaded. Train the model and place artifacts in "
                "artifacts/, then restart the service."
            ),
        )


def moderate_text(text: str, policy_mode: str = "balanced", context_mode: str = "general") -> PredictResponse:
    start = time.perf_counter()
    safety_match = detect_safety_override(text)
    intent_signal = analyze_structural_intent(text)
    moderation_result = moderation_engine.predict_with_explanation(text)
    labels = moderation_result["labels"]
    uncertainty = uncertainty_score(labels)
    decision = moderation_decision(
        labels,
        uncertainty,
        safety_match=safety_match,
        text_tokens=tokenize_text(text),
        policy_mode=policy_mode,
        context_mode=context_mode,
    )
    potential_false_positive = (
        str(decision["action"]) == "block"
        and not bool(decision["override"])
        and labels.get("threat", 0.0) <= 0.6
        and labels.get("insult", 0.0) < 0.6
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    primary_label = max(labels.items(), key=lambda item: item[1])[0]
    attention_weights = moderation_result["important_tokens"]
    tokens = list(decision["evidence"]) if list(decision["evidence"]) else [
        str(token["word"]) for token in attention_weights[:3]
    ]
    targeting_factor = 1.5 if str(decision["target"]) == "individual" else 1.0

    moderation_logger.log(
        text,
        labels,
        str(decision["action"]),
        model_only_action=str(decision["model_only_action"]),
        override=bool(decision["override"]),
        evidence=list(decision["evidence"]),
        reason=str(decision["reason"]),
        potential_false_positive=potential_false_positive,
    )
    return PredictResponse(
        input={"text": text},
        model_analysis={
            "scores": labels,
            "primary_label": primary_label,
        },
        derived_interpretation={
            "target": str(decision["target"]),
            "content_severity": str(decision["content_severity"]),
            "targeting": bool(decision["directed_at_person"]),
            "targeting_factor": targeting_factor,
            "risk_level": str(decision["risk_level"]),
            "confidence_level": str(decision["confidence_level"]),
            "content_score": float(decision["content_score"]),
            "risk_score": float(decision["risk_score"]),
            "primary_driver": str(decision["primary_driver"]),
            "metric_definitions": METRIC_DEFINITIONS,
        },
        decision={
            "action": str(decision["action"]),
            "policy_mode": str(decision["policy_mode"]),
            "context_mode": str(decision["context_mode"]),
            "action_confidence": float(decision["action_confidence"]),
            "rule_applied": rule_applied(decision),
            "decision_trace": list(decision["decision_trace"]),
        },
        explanation={
            "reason": str(decision["reason"]),
            "explanation_type": explanation_type(decision),
        },
        evidence={
            "tokens": tokens,
            "importance_scores": attention_weights,
        },
        system_info={
            "latency_ms": latency_ms,
            "model_note": MODEL_NOTE,
            "evaluation_hooks": {
                "model_only_action": str(decision["model_only_action"]),
                "hybrid_action": str(decision["action"]),
                "safety_override": bool(decision["override"]),
                "potential_false_positive": potential_false_positive,
                "latency_measured": True,
                "_intent_signal": intent_signal,
            },
        },
    )


@app.get("/ui", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok" if model_ready else "degraded",
        "model_ready": model_ready,
        "startup_error": startup_error,
    }


@app.post("/moderation_feedback", response_model=ModeratorFeedbackResponse)
def moderation_feedback(request: ModeratorFeedbackRequest) -> ModeratorFeedbackResponse:
    FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "username": request.username,
        "text": request.text,
        "original_action": request.original_action,
        "moderator_action": request.moderator_action,
        "category": request.category,
        "severity": request.severity,
        "disagreement": (
            request.moderator_action == "approve" and request.original_action != "allow"
        )
        or (
            request.moderator_action == "reject" and request.original_action == "allow"
        ),
    }
    with feedback_log_lock:
        with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    return ModeratorFeedbackResponse(status="logged")


@app.get("/model-info")
def model_info() -> dict[str, object]:
    if not METADATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Model metadata is not available.")

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {
        "model_ready": model_ready,
        "model_type": metadata.get("model_type"),
        "labels": metadata.get("labels", []),
        "max_sequence_length": metadata.get("max_sequence_length"),
        "max_vocab_size": metadata.get("max_vocab_size"),
        "validation_macro_f1_at_0_5": metadata.get("validation_macro_f1_at_0_5"),
        "validation_micro_f1_at_0_5": metadata.get("validation_micro_f1_at_0_5"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    ensure_model_ready()
    return moderate_text(request.text, request.policy_mode, request.context_mode)


@app.post("/moderate", response_model=StrictModerationResponse)
def moderate(request: PredictRequest) -> StrictModerationResponse:
    ensure_model_ready()
    response = moderate_text(request.text, request.policy_mode, request.context_mode)
    return to_strict_moderation_response(response)


@app.post("/predict_batch", response_model=list[PredictResponse])
def predict_batch(request: BatchPredictRequest | list[str]) -> list[PredictResponse]:
    ensure_model_ready()
    if isinstance(request, list):
        comments = request
        policy_mode = "balanced"
        context_mode = "general"
    else:
        comments = request.comments
        policy_mode = request.policy_mode
        context_mode = request.context_mode

    if any(not comment.strip() for comment in comments):
        raise HTTPException(status_code=422, detail="comments must not contain empty strings")
    if len(comments) > 100:
        raise HTTPException(status_code=422, detail="predict_batch supports up to 100 comments")

    return [moderate_text(comment, policy_mode, context_mode) for comment in comments]
