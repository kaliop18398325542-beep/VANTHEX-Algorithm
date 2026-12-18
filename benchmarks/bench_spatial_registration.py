"""Bounded runtime benchmark for spatial point-cloud primitives.

Example:
  python benchmarks/bench_spatial_registration.py --seconds 2 --sizes 64 128 256

Each size receives its own time budget. This is a local microbenchmark, not a
cross-machine performance claim or a soak test of a deployed service.
"""
from __future__ import annotations

import argparse
import math
import statistics
import time

from vanthex_algorithm.spatial.registration import icp_point_to_point, nearest_neighbor


def cloud(size: int):
    # Deterministic, non-grid-like coordinates reduce ambiguous correspondences.
    return tuple(
        (float(i), math.sin(i * 0.37) * 3.0, math.cos(i * 0.19) * 2.0 + (i % 7) * 0.013)
        for i in range(size)
    )


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def run_case(size: int, budget: float) -> None:
    source = cloud(size)
    target = tuple((x + 0.01, y - 0.02, z + 0.015) for x, y, z in source)
    query_count = min(size, 128)

    start = time.perf_counter()
    query_times = []
    operations = 0
    while time.perf_counter() - start < budget:
        for point in source[:query_count]:
            t0 = time.perf_counter()
            nearest_neighbor(point, target)
            query_times.append(time.perf_counter() - t0)
            operations += 1
        if len(query_times) >= 4096:
            break
    elapsed = time.perf_counter() - start

    icp_start = time.perf_counter()
    result = icp_point_to_point(source, target, max_iterations=20)
    icp_elapsed = time.perf_counter() - icp_start
    print(
        f"points={size} nn_queries={operations} "
        f"nn_elapsed_s={elapsed:.4f} nn_qps={operations / elapsed:.1f} "
        f"nn_p50_ms={statistics.median(query_times) * 1000:.4f} "
        f"nn_p95_ms={percentile(query_times, 0.95) * 1000:.4f} "
        f"icp_elapsed_s={icp_elapsed:.4f} icp_rmse={result['rmse']:.8g} "
        f"icp_fitness={result['fitness']:.3f} icp_iterations={result['iterations']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=2.0, help="time budget per point count")
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256])
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0.05 <= args.seconds <= 30:
        parser.error("--seconds must be finite and between 0.05 and 30")
    if not args.sizes or any(size < 3 or size > 5000 for size in args.sizes):
        parser.error("--sizes must contain values between 3 and 5000")
    print(f"spatial registration benchmark: per-size budget={args.seconds:.2f}s")
    for size in args.sizes:
        run_case(size, args.seconds)


if __name__ == "__main__":
    main()
