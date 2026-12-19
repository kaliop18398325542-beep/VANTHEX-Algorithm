"""Fair-information synthetic comparison harness for routing algorithms.

Every policy may use only telemetry observed from nodes it previously selected.
The simulator generates all node outcomes internally, but does not expose
unselected outcomes to any policy. Results are synthetic, not production proof.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time

from vanthex_algorithm.server import EWMASelector, PowerOfTwoChoices, VXFBalancer


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
    return ordered[index]


def ewma(previous: float | None, observed: float, alpha: float = 0.2) -> float:
    return observed if previous is None else alpha * observed + (1.0 - alpha) * previous


def run(repeats: int, requests: int, seed: int) -> dict[str, dict[str, float]]:
    names = ("node-a", "node-b", "node-c")
    profiles = {
        "node-a": (0.045, 0.012, 0.015),
        "node-b": (0.070, 0.003, 0.004),
        "node-c": (0.055, 0.007, 0.010),
    }
    labels = ("round_robin", "power_of_two", "ewma", "static_fusion", "vxf")
    aggregate: dict[str, list[float]] = {name: [] for name in labels}
    failures = {name: 0 for name in labels}
    switches = {name: 0 for name in labels}

    for repeat in range(repeats):
        rng = random.Random(seed + repeat)
        vxf = VXFBalancer(
            names, scales=(0.1, 20.0, 0.05),
            weights=(0.45, 0.35, 0.20),
            exploration=0.04, switch_margin=0.04,
            max_error_rate=0.85, min_samples_for_ejection=8,
        )
        ewma_selector = EWMASelector(names, alpha=0.2)
        p2c = PowerOfTwoChoices(names, rng=random.Random(seed + repeat + 100_003))
        rr_index = 0
        previous = {name: None for name in labels}
        queue_estimate = {name: 10.0 for name in names}
        static_estimate = {
            name: {"latency": None, "queue": None, "error": None, "samples": 0}
            for name in names
        }

        for step in range(requests):
            dynamic = step >= requests // 2
            # Outcomes are hidden from selectors until after they choose.
            outcomes = {}
            for node in names:
                base_latency, queue_rate, failure_rate = profiles[node]
                queue = max(
                    0.0,
                    rng.gauss(5.0 + (18 if dynamic and node == "node-a" else 0), 3.0),
                )
                latency = max(
                    0.001,
                    rng.gauss(base_latency + queue * queue_rate, base_latency * 0.12),
                )
                failed = rng.random() < (
                    failure_rate * (3 if dynamic and node == "node-a" else 1)
                )
                outcomes[node] = (latency, queue, failed)

            rr_node = names[rr_index % len(names)]
            rr_index += 1
            p2c_node = p2c.select(queue_estimate)
            ewma_node = ewma_selector.select()
            static_node = min(
                names,
                key=lambda node: (
                    0.45 * min(10.0, (
                        static_estimate[node]["latency"] / 0.1
                        if static_estimate[node]["latency"] is not None else 1.0
                    ))
                    + 0.35 * min(10.0, (
                        static_estimate[node]["queue"] / 20.0
                        if static_estimate[node]["queue"] is not None else 1.0
                    ))
                    + 0.20 * min(10.0, (
                        static_estimate[node]["error"] / 0.05
                        if static_estimate[node]["error"] is not None else 1.0
                    ))
                ),
            )
            vxf_node = vxf.select()
            selected = {
                "round_robin": rr_node,
                "power_of_two": p2c_node,
                "ewma": ewma_node,
                "static_fusion": static_node,
                "vxf": vxf_node,
            }

            # Each policy receives feedback only for its own selected node.
            for label, node in selected.items():
                latency, queue, failed = outcomes[node]
                aggregate[label].append(latency)
                failures[label] += int(failed)
                if previous[label] is not None and previous[label] != node:
                    switches[label] += 1
                previous[label] = node

            latency, queue, failed = outcomes[rr_node]
            # RR has no adaptive state.
            latency, queue, failed = outcomes[p2c_node]
            queue_estimate[p2c_node] = ewma(queue_estimate[p2c_node], queue)
            latency, queue, failed = outcomes[ewma_node]
            ewma_selector.record(ewma_node, latency)
            latency, queue, failed = outcomes[static_node]
            estimate = static_estimate[static_node]
            estimate["latency"] = ewma(estimate["latency"], latency)
            estimate["queue"] = ewma(estimate["queue"], queue)
            estimate["error"] = ewma(estimate["error"], float(failed))
            estimate["samples"] += 1
            latency, queue, failed = outcomes[vxf_node]
            vxf.record(vxf_node, latency=latency, queue_depth=queue, success=not failed)

            if step and step % 50 == 0:
                vxf.update_sla_pressure(
                    latency_pressure=0.3 if dynamic else 0.0,
                    queue_pressure=0.5 if dynamic else 0.0,
                    error_pressure=0.2 if dynamic else 0.0,
                )

    result = {}
    for name, values in aggregate.items():
        total = len(values)
        result[name] = {
            "mean_latency_ms": statistics.fmean(values) * 1000,
            "p50_latency_ms": percentile(values, 0.50) * 1000,
            "p95_latency_ms": percentile(values, 0.95) * 1000,
            "p99_latency_ms": percentile(values, 0.99) * 1000,
            "failure_rate": failures[name] / total if total else 0.0,
            "route_switches": float(switches[name]),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--requests", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1 or args.requests < 20:
        parser.error("repeats 必须 >= 1，requests 必须 >= 20")
    started = time.perf_counter()
    results = run(args.repeats, args.requests, args.seed)
    print(f"seed={args.seed} repeats={args.repeats} requests_per_repeat={args.requests}")
    for name, metrics in results.items():
        print(name, " ".join(f"{key}={value:.4f}" for key, value in metrics.items()))
    print(f"elapsed_seconds={time.perf_counter() - started:.4f}")
    print("NOTE: fair-information synthetic simulation only; not production evidence.")


if __name__ == "__main__":
    main()
