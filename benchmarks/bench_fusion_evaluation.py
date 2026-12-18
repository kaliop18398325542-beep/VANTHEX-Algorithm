"""Small local benchmark for FusionEvaluationEngine; not a production load test."""
from __future__ import annotations
import argparse
import time
from vanthex_algorithm.evaluation import FusionEvaluationEngine, MetricSpec

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=int, default=30000)
    args = parser.parse_args()
    if args.observations < 1 or args.observations > 2_000_000:
        parser.error("--observations must be between 1 and 2000000")
    engine = FusionEvaluationEngine([
        MetricSpec("latency", "server", 0, 1, "lower", 0.5),
        MetricSpec("error_rate", "server", 0, 1, "lower", 0.5),
    ])
    started = time.perf_counter()
    for index in range(args.observations):
        subject = f"node-{index % 8}"
        engine.observe(subject, "latency", value=(index % 100) / 100)
        engine.observe(subject, "error_rate", value=(index % 7) / 100)
    ingest_seconds = time.perf_counter() - started
    started = time.perf_counter()
    reports = [engine.evaluate(f"node-{index}") for index in range(8)]
    evaluate_seconds = time.perf_counter() - started
    print(f"observations={args.observations}")
    print(f"ingest_seconds={ingest_seconds:.6f}")
    print(f"ingest_ops_per_second={args.observations * 2 / ingest_seconds:.1f}")
    print(f"evaluate_8_seconds={evaluate_seconds:.6f}")
    print(f"sample_score={reports[0].score}")
    print(f"sample_coverage={reports[0].coverage}")

if __name__ == "__main__":
    main()
