"""Deterministic multi-seed parameter sweep for VXF.

Synthetic experiment only. It ranks configurations by latency, failures and
route churn; it does not establish production performance or general superiority.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
from itertools import product


NODES = ("node-a", "node-b", "node-c")
PROFILES = {
    "node-a": (0.045, 0.012, 0.015),
    "node-b": (0.070, 0.003, 0.004),
    "node-c": (0.055, 0.007, 0.010),
}


def evaluate(seed: int, requests: int, margin: float, exploration: float,
             learning_rate: float) -> tuple[float, float, float]:
    rng = random.Random(seed)
    states = {n: {"lat": None, "queue": None, "error": 0.0, "samples": 0}
              for n in NODES}
    weights = [0.45, 0.35, 0.20]
    total_samples = 0
    current = previous = None
    latencies: list[float] = []
    failures = switches = 0

    def score(node: str) -> float:
        state = states[node]
        latency = 0.1 if state["lat"] is None else state["lat"]
        queue = 20.0 if state["queue"] is None else state["queue"]
        features = (min(10.0, latency / 0.1),
                    min(10.0, queue / 20.0),
                    min(10.0, state["error"] / 0.05))
        exploitation = sum(w * x for w, x in zip(weights, features))
        if not total_samples or exploration == 0:
            return exploitation
        uncertainty = min(1.0, math.sqrt(
            math.log1p(total_samples) / (1 + state["samples"])))
        return exploitation - exploration * uncertainty

    for step in range(requests):
        dynamic = step >= requests // 2
        observations = {}
        for node in NODES:
            base, queue_rate, failure_rate = PROFILES[node]
            queue = max(0.0, rng.gauss(
                5.0 + (18.0 if dynamic and node == "node-a" else 0.0), 3.0))
            latency = max(0.001, rng.gauss(
                base + queue * queue_rate, base * 0.12))
            failed = rng.random() < failure_rate * (
                3 if dynamic and node == "node-a" else 1)
            observations[node] = (latency, queue, failed)

        eligible = [n for n in NODES if not (
            states[n]["samples"] >= 8 and states[n]["error"] > 0.85)]
        if not eligible:
            eligible = list(NODES)
        best = min(eligible, key=score)
        if current in eligible and best != current:
            if score(current) - score(best) <= margin:
                chosen = current
            else:
                chosen = best
        else:
            chosen = best
        current = chosen

        latency, queue, failed = observations[chosen]
        latencies.append(latency)
        failures += int(failed)
        if previous is not None and previous != chosen:
            switches += 1
        previous = chosen

        state = states[chosen]
        state["lat"] = latency if state["lat"] is None else (
            0.2 * latency + 0.8 * state["lat"])
        state["queue"] = queue if state["queue"] is None else (
            0.2 * queue + 0.8 * state["queue"])
        state["error"] = 0.2 * int(failed) + 0.8 * state["error"]
        state["samples"] += 1
        total_samples += 1

        if step and step % 50 == 0 and learning_rate:
            pressure = (0.3 if dynamic else 0.0,
                        0.5 if dynamic else 0.0,
                        0.2 if dynamic else 0.0)
            updated = [
                (max(w, 1e-12) if p > 0 else w)
                * math.exp(min(20.0, learning_rate * p))
                for w, p in zip(weights, pressure)
            ]
            norm = sum(updated)
            weights = [v / norm for v in updated]

    return (statistics.fmean(latencies) * 1000,
            failures / requests * 100,
            float(switches))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    if args.repeats < 2 or args.requests < 100:
        parser.error("repeats must be >= 2 and requests must be >= 100")

    margins = (0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08)
    explorations = (0.00, 0.02, 0.04, 0.08)
    learning_rates = (0.00, 0.05, 0.10, 0.15)
    rows = []
    for margin, exploration, learning_rate in product(
            margins, explorations, learning_rates):
        samples = [evaluate(args.seed + i, args.requests, margin,
                            exploration, learning_rate)
                   for i in range(args.repeats)]
        means = [statistics.fmean(x[j] for x in samples) for j in range(3)]
        stds = [statistics.pstdev(x[j] for x in samples) for j in range(3)]
        rows.append((means, stds, margin, exploration, learning_rate))

    rows.sort(key=lambda row: (row[0][0], row[0][1], row[0][2]))
    print(f"seeds={args.seed}..{args.seed + args.repeats - 1} "
          f"repeats={args.repeats} requests_per_repeat={args.requests}")
    print("rank mean_latency_ms failure_pct switches | std_latency std_failure "
          "std_switch | margin exploration learning_rate")
    for rank, (means, stds, margin, exploration, learning_rate) in enumerate(
            rows[:15], 1):
        print(f"{rank:02d} {means[0]:.3f} {means[1]:.3f} {means[2]:.2f} | "
              f"{stds[0]:.3f} {stds[1]:.3f} {stds[2]:.2f} | "
              f"{margin:.2f} {exploration:.2f} {learning_rate:.2f}")
    print("NOTE: synthetic tuning diagnostic only; not a production benchmark.")


if __name__ == "__main__":
    main()
