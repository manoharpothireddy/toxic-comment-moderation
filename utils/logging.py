from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from utils.config import MODERATION_LOG_PATH


class JsonlModerationLogger:
    def __init__(self, path: Path = MODERATION_LOG_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(
        self,
        text: str,
        labels: dict[str, float],
        action: str,
        model_only_action: str | None = None,
        override: bool = False,
        evidence: list[str] | None = None,
        reason: str | None = None,
        potential_false_positive: bool = False,
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input_text": text,
            "moderation_model_scores": labels,
            "moderation_decision": action,
            "model_only_action": model_only_action,
            "override": override,
            "evidence": evidence or [],
            "reason": reason,
            "model_underestimated": bool(override and model_only_action != "block"),
            "potential_false_positive": potential_false_positive,
        }
        line = json.dumps(event, ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
