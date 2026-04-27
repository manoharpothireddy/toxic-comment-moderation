from __future__ import annotations

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import requests


SAMPLE_TEXTS = [
    "Thanks for the detailed explanation, this helped a lot.",
    "You are an idiot and nobody wants you here.",
    "I disagree with this proposal but appreciate the effort.",
    "Shut up, this is the worst comment I have ever seen.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure API latency and throughput.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=1)
    return parser.parse_args()


def send_request(url: str, text: str) -> tuple[float, int]:
    start = time.perf_counter()
    response = requests.post(url, json={"text": text}, timeout=10)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms, response.status_code


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(send_request, args.url, SAMPLE_TEXTS[index % len(SAMPLE_TEXTS)])
            for index in range(args.requests)
        ]
        results = [future.result() for future in futures]

    elapsed = time.perf_counter() - started
    latencies = [latency for latency, status in results if status == 200]
    failures = len(results) - len(latencies)

    if not latencies:
        raise RuntimeError(f"All requests failed. Failures: {failures}")

    print(
        {
            "requests": args.requests,
            "concurrency": args.concurrency,
            "successful": len(latencies),
            "failed": failures,
            "average_latency_ms": round(statistics.mean(latencies), 3),
            "p95_latency_ms": round(statistics.quantiles(latencies, n=20)[18], 3),
            "throughput_requests_per_sec": round(len(latencies) / elapsed, 3),
        }
    )


if __name__ == "__main__":
    main()
