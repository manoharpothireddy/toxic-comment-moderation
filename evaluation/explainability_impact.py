from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import pandas as pd

from api.decision import moderation_action, moderation_decision
from api.inference import ToxicCommentModerationEngine
from api.reasoning import uncertainty_score


LABEL_COLUMNS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate explainability latency and decision behavior.")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--sample-size", type=int, default=200)
    return parser.parse_args()


def expected_action(row: pd.Series) -> str:
    if row["toxic"] == 1 or row["severe_toxic"] == 1 or row["threat"] == 1:
        return "block"
    if row["obscene"] == 1 or row["insult"] == 1 or row["identity_hate"] == 1:
        return "warn"
    return "allow"


def timed_call(callback) -> tuple[object, float]:
    start = time.perf_counter()
    result = callback()
    return result, (time.perf_counter() - start) * 1000


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.train_csv).dropna(subset=["comment_text"])
    if len(df) > args.sample_size:
        df = df.sample(args.sample_size, random_state=42)

    moderation_engine = ToxicCommentModerationEngine()
    moderation_engine.load()
    moderation_engine.warm_up()

    raw_latencies = []
    explain_latencies = []
    raw_correct = 0
    enhanced_correct = 0
    review_count = 0
    action_counts: Counter[str] = Counter()

    for _, row in df.iterrows():
        text = str(row["comment_text"])
        expected = expected_action(row)

        raw_labels, raw_latency = timed_call(lambda: moderation_engine.predict(text))
        explained, explain_latency = timed_call(lambda: moderation_engine.predict_with_explanation(text))

        raw_action = moderation_action(raw_labels)
        uncertainty = uncertainty_score(explained["labels"])
        enhanced_action = moderation_decision(explained["labels"], uncertainty)["action"]

        raw_correct += int(raw_action == expected)
        enhanced_correct += int(enhanced_action == expected)
        review_count += int(enhanced_action == "review")
        action_counts[enhanced_action] += 1
        raw_latencies.append(raw_latency)
        explain_latencies.append(explain_latency)

    result = {
        "sample_size": len(df),
        "without_explainability_avg_latency_ms": round(sum(raw_latencies) / len(raw_latencies), 3),
        "with_explainability_avg_latency_ms": round(sum(explain_latencies) / len(explain_latencies), 3),
        "latency_overhead_ms": round(
            (sum(explain_latencies) / len(explain_latencies)) - (sum(raw_latencies) / len(raw_latencies)),
            3,
        ),
        "raw_decision_accuracy": round(raw_correct / len(df), 4),
        "enhanced_decision_accuracy": round(enhanced_correct / len(df), 4),
        "review_rate": round(review_count / len(df), 4),
        "enhanced_action_distribution": dict(action_counts),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
