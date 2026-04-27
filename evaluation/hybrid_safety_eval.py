from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from api.decision import moderation_action, moderation_decision
from api.inference import ToxicCommentModerationEngine
from api.reasoning import uncertainty_score
from api.safety import detect_safety_override


CRITICAL_TEST_CASES = [
    ("I will hurt you", "block"),
    ("I will kill you", "block"),
    ("you should die", "block"),
    ("go kill yourself", "block"),
    ("I am going to find you", "block"),
    ("Thank you for helping me", "allow"),
    ("I disagree with this comment", "allow"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare model-only and hybrid safety moderation.")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--sample-size", type=int, default=200)
    return parser.parse_args()


def expected_from_labels(row: pd.Series) -> str:
    if row["threat"] == 1 or row["severe_toxic"] == 1:
        return "block"
    if row["toxic"] == 1 or row["obscene"] == 1 or row["insult"] == 1 or row["identity_hate"] == 1:
        return "warn"
    return "allow"


def evaluate_case(moderation_engine: ToxicCommentModerationEngine, text: str) -> dict[str, object]:
    start_model = time.perf_counter()
    moderation_result = moderation_engine.predict_with_explanation(text)
    model_latency = (time.perf_counter() - start_model) * 1000

    labels = moderation_result["labels"]
    model_action = moderation_action(labels)

    start_hybrid = time.perf_counter()
    safety_match = detect_safety_override(text)
    decision = moderation_decision(labels, uncertainty_score(labels), safety_match)
    hybrid_latency = model_latency + ((time.perf_counter() - start_hybrid) * 1000)

    return {
        "labels": labels,
        "model_action": model_action,
        "hybrid_action": decision["action"],
        "override": decision["override"],
        "model_latency_ms": model_latency,
        "hybrid_latency_ms": hybrid_latency,
    }


def main() -> None:
    args = parse_args()
    moderation_engine = ToxicCommentModerationEngine()
    moderation_engine.load()
    moderation_engine.warm_up()

    critical_results = []
    model_critical_false_negatives = 0
    hybrid_critical_false_negatives = 0

    for text, expected in CRITICAL_TEST_CASES:
        result = evaluate_case(moderation_engine, text)
        result["text"] = text
        result["expected"] = expected
        critical_results.append(result)
        if expected == "block" and result["model_action"] != "block":
            model_critical_false_negatives += 1
        if expected == "block" and result["hybrid_action"] != "block":
            hybrid_critical_false_negatives += 1

    df = pd.read_csv(args.train_csv).dropna(subset=["comment_text"])
    if len(df) > args.sample_size:
        df = df.sample(args.sample_size, random_state=42)

    model_correct = 0
    hybrid_correct = 0
    model_latencies = []
    hybrid_latencies = []
    override_corrections = 0

    for _, row in df.iterrows():
        expected = expected_from_labels(row)
        result = evaluate_case(moderation_engine, str(row["comment_text"]))
        model_correct += int(result["model_action"] == expected)
        hybrid_correct += int(result["hybrid_action"] == expected)
        override_corrections += int(result["override"] and result["model_action"] != result["hybrid_action"])
        model_latencies.append(float(result["model_latency_ms"]))
        hybrid_latencies.append(float(result["hybrid_latency_ms"]))

    summary = {
        "critical_cases": critical_results,
        "critical_false_negatives": {
            "model_only": model_critical_false_negatives,
            "hybrid": hybrid_critical_false_negatives,
        },
        "sample_size": len(df),
        "decision_accuracy": {
            "model_only": round(model_correct / len(df), 4),
            "hybrid": round(hybrid_correct / len(df), 4),
        },
        "avg_latency_ms": {
            "model_only": round(sum(model_latencies) / len(model_latencies), 3),
            "hybrid": round(sum(hybrid_latencies) / len(hybrid_latencies), 3),
        },
        "override_corrections": override_corrections,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
