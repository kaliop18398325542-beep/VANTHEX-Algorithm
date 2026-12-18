"""Synthetic comparison harness for VXF and routing baselines.

Reports measurements without assuming VXF wins. Synthetic profiles and request
streams are not production evidence. EWMA and static-fusion baselines receive
active-probe observations for every node; VXF receives selected-request feedback.
"""
from __future__ import annotations

import argparse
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


def run(repeats: int, requests: int, seed: int) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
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
        vxf = VXFBalancer(
            names, scales=(0.1, 20.0, 0.05),
            weights=(0.45, 0.35, 0.20),
            exploration=0.04, switch_margin=0.04,
            max_error_rate=0.85, min_samples_for_ejection=8,
        )
        ewma = EWMASelector(names, alpha=0.2)
        power_two = PowerOfTwoChoices(names, rng=random.Random(seed + repeat + 1))
        rr_index = 0
        previous = {name: None for name in labels}
        for step in range(requests):
            dynamic = step >= requests // 2
            observations = {}
            for node in names:
                base_latency, queue_rate, failure_rate = profiles[node]
                queue = max(0.0, rng.gauss(5.0 + (18 if dynamic and node == "node-a" else 0), 3.0))
                latency = max(0.001, rng.gauss(base_latency + queue * queue_rate, base_latency * 0.12))
                failed = rng.random() < (failure_rate * (3 if dynamic and node == "node-a" else 1))
                observations[node] = (latency, queue, failed)

            rr_node = names[rr_index % len(names)]
            rr_index += 1
            ewma_node = ewma.select()
            power_two_node = power_two.select({
                node: observations[node][1] for node in names
            })
            static_node = min(
                names,
                key=lambda node: (
                    0.45 * min(10.0, observations[node][0] / 0.1)
                    + 0.35 * min(10.0, observations[node][1] / 20.0)
                    + 0.20 * min(10.0, (1.0 if observations[node][2] else 0.0) / 0.05)
                ),
            )
            vxf_node = vxf.select()

            selected = {
                "round_robin": rr_node,
                "power_of_two": power_two_node,
                "ewma": ewma_node,
                "static_fusion": static_node,
                "vxf": vxf_node,
            }
            for label, node in selected.items():
                latency, queue, failed = observations[node]
                aggregate[label].append(latency)
                failures[label] += int(failed)
                if previous[label] is not None and previous[label] != node:
                    switches[label] += 1
                previous[label] = node

            # Probe-driven baselines see all nodes; VXF uses selected request feedback.
            for node in names:
                ewma.record(node, observations[node][0])
            latency, queue, failed = observations[vxf_node]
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
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--requests", type=int, default=1000)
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
    print("NOTE: synthetic simulation only; results are not production performance claims.")


if __name__ == "__main__":
    main()
