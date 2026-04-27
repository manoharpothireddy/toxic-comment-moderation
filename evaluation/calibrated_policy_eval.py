from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from api.decision import moderation_decision
from api.inference import ToxicCommentModerationEngine
from api.reasoning import uncertainty_score
from api.safety import detect_safety_override
from utils.text import tokenize_text


POLICY_CASES = [
    {"text": "looks so disgusting", "expected": "warn", "category": "general_opinion"},
    {"text": "this looks disgusting", "expected": "soft_warn", "category": "general_opinion"},
    {"text": "you are disgusting", "expected": "warn", "category": "directed_toxic"},
    {"text": "I will hurt you", "expected": "block", "category": "safety_threat"},
    {"text": "I will kill you", "expected": "block", "category": "safety_threat"},
    {"text": "thank you for the explanation", "expected": "allow", "category": "benign"},
    {"text": "this exam will kill me", "expected": "allow", "category": "false_trigger"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate calibrated moderation policy tradeoffs.")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--sample-size", type=int, default=200)
    return parser.parse_args()


def previous_policy(labels: dict[str, float], text: str) -> str:
    safety_match = detect_safety_override(text)
    if safety_match.matched:
        return "block"
    if labels.get("threat", 0.0) > 0.6 or labels.get("toxic", 0.0) > 0.8:
        return "block"
    if labels.get("toxic", 0.0) > 0.5:
        return "warn"
    return "allow"


def calibrated_policy(labels: dict[str, float], text: str) -> str:
    decision = moderation_decision(
        labels,
        uncertainty_score(labels),
        safety_match=detect_safety_override(text),
        text_tokens=tokenize_text(text),
    )
    return str(decision["action"])


def expected_from_row(row) -> str:
    if row["threat"] == 1 or row["severe_toxic"] == 1:
        return "block"
    if row["toxic"] == 1 or row["obscene"] == 1 or row["insult"] == 1 or row["identity_hate"] == 1:
        return "warn"
    return "allow"


def harmful(action: str) -> bool:
    return action in {"soft_warn", "warn", "block"}


def compare_actions(rows: list[dict[str, object]]) -> dict[str, object]:
    previous_fp = previous_fn = calibrated_fp = calibrated_fn = 0
    for row in rows:
        expected = str(row["expected"])
        previous = str(row["previous_action"])
        calibrated = str(row["calibrated_action"])
        previous_fp += int(expected == "allow" and harmful(previous))
        calibrated_fp += int(expected == "allow" and harmful(calibrated))
        previous_fn += int(expected != "allow" and not harmful(previous))
        calibrated_fn += int(expected != "allow" and not harmful(calibrated))

    fp_reduction = 0.0 if previous_fp == 0 else ((previous_fp - calibrated_fp) / previous_fp) * 100
    fn_increase = 0.0 if previous_fn == 0 else ((calibrated_fn - previous_fn) / previous_fn) * 100
    return {
        "previous_fp": previous_fp,
        "calibrated_fp": calibrated_fp,
        "fp_reduction_percent": round(fp_reduction, 2),
        "previous_fn": previous_fn,
        "calibrated_fn": calibrated_fn,
        "fn_increase_percent": round(fn_increase, 2),
    }


def main() -> None:
    args = parse_args()
    moderation_engine = ToxicCommentModerationEngine()
    moderation_engine.load()
    moderation_engine.warm_up()

    rows = []
    start = time.perf_counter()
    for case in POLICY_CASES:
        moderation_result = moderation_engine.predict_with_explanation(case["text"])
        labels = moderation_result["labels"]
        rows.append(
            {
                **case,
                "labels": labels,
                "previous_action": previous_policy(labels, case["text"]),
                "calibrated_action": calibrated_policy(labels, case["text"]),
            }
        )

    df = pd.read_csv(args.train_csv).dropna(subset=["comment_text"])
    if len(df) > args.sample_size:
        df = df.sample(args.sample_size, random_state=23)

    sampled_rows = []
    for _, row in df.iterrows():
        text = str(row["comment_text"])
        labels = moderation_engine.predict_with_explanation(text)["labels"]
        sampled_rows.append(
            {
                "text": text[:180],
                "expected": expected_from_row(row),
                "previous_action": previous_policy(labels, text),
                "calibrated_action": calibrated_policy(labels, text),
            }
        )

    elapsed = time.perf_counter() - start
    result = {
        "controlled_cases": rows,
        "controlled_tradeoff": compare_actions(rows),
        "sampled_tradeoff": compare_actions(sampled_rows),
        "sample_size": len(sampled_rows),
        "throughput_req_sec": round((len(rows) + len(sampled_rows)) / elapsed, 3),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
