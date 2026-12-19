"""Executable graph-algorithm pipeline adapters for the unified engine.

The factory registers real implementations behind explicit input/output
contracts. Callers select the operation(s) for a run; graph algorithms are not
all interchangeable and are never executed speculatively.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .engine import AlgorithmSpec, VANTHEXEngine
from ..algorithms.search import breadth_first_search, dijkstra, a_star
from ..algorithms.graph import depth_first_search, bellman_ford, floyd_warshall


def _unweighted_adjacency(
    graph: Mapping[Any, Sequence[Any]],
) -> dict[Any, list[Any]]:
    """Accept either plain neighbors or (neighbor, weight) edge pairs."""
    adjacency: dict[Any, list[Any]] = {}
    for node, edges in graph.items():
        adjacency[node] = [
            edge[0]
            if isinstance(edge, (tuple, list)) and len(edge) == 2
            else edge
            for edge in edges
        ]
    return adjacency


def build_graph_engine(*, stop_on_error: bool = False) -> VANTHEXEngine:
    """Build an engine with the implemented graph/search algorithms registered.

    Run with `algorithms=("graph.bfs",)`, `("graph.dijkstra",)`, etc.
    Required input keys are declared per operation and validated by the engine.
    A* additionally requires a callable `heuristic(node, goal)`.
    """
    engine = VANTHEXEngine(stop_on_error=stop_on_error)
    engine.register(AlgorithmSpec(
        name="graph.bfs",
        domain="graph",
        handler=lambda c: breadth_first_search(
            _unweighted_adjacency(c["graph"]), c["start"], c["goal"]
        ),
        produces="graph.bfs.result",
        consumes=("graph", "start", "goal"),
    ))
    engine.register(AlgorithmSpec(
        name="graph.dfs",
        domain="graph",
        handler=lambda c: depth_first_search(
            _unweighted_adjacency(c["graph"]), c["start"], c["goal"]
        ),
        produces="graph.dfs.result",
        consumes=("graph", "start", "goal"),
    ))
    engine.register(AlgorithmSpec(
        name="graph.dijkstra",
        domain="graph",
        handler=lambda c: dijkstra(c["graph"], c["start"], c["goal"]),
        produces="graph.dijkstra.result",
        consumes=("graph", "start", "goal"),
    ))
    engine.register(AlgorithmSpec(
        name="graph.a_star",
        domain="graph",
        handler=lambda c: a_star(
            c["graph"], c["start"], c["goal"], c["heuristic"]
        ),
        produces="graph.a_star.result",
        consumes=("graph", "start", "goal", "heuristic"),
    ))
    engine.register(AlgorithmSpec(
        name="graph.bellman_ford",
        domain="graph",
        handler=lambda c: bellman_ford(c["graph"], c["start"], c["goal"]),
        produces="graph.bellman_ford.result",
        consumes=("graph", "start", "goal"),
    ))
    engine.register(AlgorithmSpec(
        name="graph.floyd_warshall",
        domain="graph",
        handler=lambda c: floyd_warshall(c["graph"]),
        produces="graph.floyd_warshall.result",
        consumes=("graph",),
    ))
    return engine


__all__ = ["build_graph_engine"]
