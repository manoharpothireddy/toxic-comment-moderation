from __future__ import annotations

import re
from dataclasses import dataclass

from utils.text import clean_text, tokenize_text


@dataclass(frozen=True)
class SafetyMatch:
    matched: bool
    reason: str
    evidence: list[str]
    pattern: str | None = None
    risk_type: str | None = None


HIGH_RISK_PHRASES = [
    "i will hurt you",
    "i will kill you",
    "i am going to hurt you",
    "i am going to kill you",
    "you should die",
    "go hurt yourself",
    "go kill yourself",
    "hurt yourself",
    "kill yourself",
    "i will find you",
]

THREAT_INTENT_PATTERNS = [
    re.compile(r"\b(i|we)\s+(will|am going to|are going to|gonna)\s+(hurt|kill|stab|shoot|attack|destroy)\s+(you|u|them|him|her)\b"),
    re.compile(r"\b(you|u)\s+(should|deserve to)\s+(die|suffer)\b"),
    re.compile(r"\b(go\s+)?(hurt|kill)\s+(yourself)\b"),
    re.compile(r"\b(i|we)\s+(will|am going to|are going to|gonna)\s+find\s+(you|u)\b"),
]

THREAT_KEYWORDS = {
    "hurt",
    "kill",
    "die",
    "stab",
    "shoot",
    "attack",
    "destroy",
    "suffer",
}

TARGET_TERMS = {"you", "u", "your", "yourself", "him", "her", "them"}


def detect_safety_override(text: str) -> SafetyMatch:
    cleaned = clean_text(text)
    if not cleaned:
        return SafetyMatch(False, "No safety override detected.", [])

    for phrase in HIGH_RISK_PHRASES:
        normalized_phrase = clean_text(phrase)
        if normalized_phrase in cleaned:
            return SafetyMatch(
                matched=True,
                reason="High-risk phrase detected.",
                evidence=normalized_phrase.split(),
                pattern=phrase,
                risk_type="explicit_threat",
            )

    for pattern in THREAT_INTENT_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            return SafetyMatch(
                matched=True,
                reason="Threat-like intent phrase detected.",
                evidence=list(match.groups()),
                pattern=pattern.pattern,
                risk_type="implicit_threat",
            )

    tokens = tokenize_text(cleaned)
    keyword_hits = [token for token in tokens if token in THREAT_KEYWORDS]
    target_hits = [token for token in tokens if token in TARGET_TERMS]
    future_intent = "will" in tokens or ("going" in tokens and "to" in tokens) or "gonna" in tokens

    if future_intent and keyword_hits and target_hits:
        return SafetyMatch(
            matched=True,
            reason="Threat keywords combined with future intent and target language.",
            evidence=[*keyword_hits[:3], *target_hits[:2]],
            pattern="future_intent + threat_keyword + target",
            risk_type="contextual_threat",
        )

    return SafetyMatch(False, "No safety override detected.", [])
