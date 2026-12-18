"""Small, dependency-free benchmark smoke suite.

Run with: python benchmarks/bench_algorithms.py --repeats 5
Numbers are local measurements, not portable performance claims.
"""
from __future__ import annotations

import argparse
import random
import statistics
import time

from vanthex_algorithm import (
    breadth_first_search,
    dijkstra,
    matrix_multiply,
    solve_linear_system,
)


def measure(name, function, repeats):
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        samples.append(time.perf_counter() - started)
    print(
        f"{name:28s} median={statistics.median(samples):.6f}s "
        f"min={min(samples):.6f}s repeats={repeats}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--size", type=int, default=40)
    args = parser.parse_args()
    if args.repeats < 1 or args.size < 2:
        parser.error("--repeats must be >= 1 and --size must be >= 2")

    size = args.size
    graph = {
        node: [(node + 1, 1.0), (node + 2, 2.0)]
        for node in range(size - 2)
    }
    graph[size - 2] = [(size - 1, 1.0)]
    graph[size - 1] = []
    unweighted = {node: [target for target, _ in edges] for node, edges in graph.items()}
    rng = random.Random(20261218)
    left = [[rng.random() for _ in range(size)] for _ in range(size)]
    right = [[rng.random() for _ in range(size)] for _ in range(size)]
    diagonal = [[float(row == col) * 2.0 for col in range(size)] for row in range(size)]
    rhs = [float(row + 1) * 2.0 for row in range(size)]

    print(f"VANTHEX-Algorithm benchmark | size={size} | seed=20261218")
    measure("BFS path", lambda: breadth_first_search(unweighted, 0, size - 1), args.repeats)
    measure("Dijkstra path", lambda: dijkstra(graph, 0, size - 1), args.repeats)
    measure("Dense matrix multiply", lambda: matrix_multiply(left, right), args.repeats)
    measure("Gaussian elimination", lambda: solve_linear_system(diagonal, rhs), args.repeats)


if __name__ == "__main__":
    main()
