from collections import deque
from collections.abc import Callable, Mapping, Sequence
from heapq import heappop, heappush
from itertools import count
import math
from typing import Hashable, TypeVar

Node = TypeVar("Node", bound=Hashable)


def breadth_first_search(
    graph: Mapping[Node, Sequence[Node]], start: Node, goal: Node
) -> list[Node] | None:
    """Find a minimum-edge path in an unweighted graph in O(V+E)."""
    queue = deque([start])
    parent: dict[Node, Node | None] = {start: None}
    while queue:
        node = queue.popleft()
        if node == goal:
            path: list[Node] = []
            cursor: Node | None = node
            while cursor is not None:
                path.append(cursor)
                cursor = parent[cursor]
            return list(reversed(path))
        for neighbor in graph.get(node, ()):
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)
    return None


def _validated_cost(weight: float, algorithm: str) -> float:
    try:
        cost = float(weight)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{algorithm} 边权必须是数值") from exc
    if cost < 0 or not math.isfinite(cost):
        raise ValueError(f"{algorithm} 要求边权为有限非负数")
    return cost


def _validate_nonnegative_graph(
    graph: Mapping[Node, Sequence[tuple[Node, float]]], algorithm: str
) -> None:
    """Validate all edges so early target exit cannot hide invalid weights."""
    for edges in graph.values():
        for edge in edges:
            try:
                _, weight = edge
            except (TypeError, ValueError) as exc:
                raise ValueError("每条边必须是 (neighbor, weight)") from exc
            _validated_cost(weight, algorithm)


def _reconstruct_path(parent: Mapping[Node, Node | None], goal: Node) -> list[Node]:
    path: list[Node] = []
    cursor: Node | None = goal
    while cursor is not None:
        path.append(cursor)
        cursor = parent[cursor]
    return list(reversed(path))


def dijkstra(
    graph: Mapping[Node, Sequence[tuple[Node, float]]],
    start: Node,
    goal: Node,
) -> tuple[float, list[Node]] | None:
    """Return (minimum_cost, path); every graph edge must have finite weight >= 0."""
    _validate_nonnegative_graph(graph, "Dijkstra")
    serial = count()
    distances: dict[Node, float] = {start: 0.0}
    parent: dict[Node, Node | None] = {start: None}
    heap = [(0.0, next(serial), start)]
    while heap:
        distance, _, node = heappop(heap)
        if distance != distances.get(node):
            continue
        if node == goal:
            return distance, _reconstruct_path(parent, node)
        for neighbor, weight in graph.get(node, ()):
            candidate = distance + float(weight)
            if not math.isfinite(candidate):
                raise ArithmeticError("Dijkstra 路径代价溢出为非有限数")
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                parent[neighbor] = node
                heappush(heap, (candidate, next(serial), neighbor))
    return None


def a_star(
    graph: Mapping[Node, Sequence[tuple[Node, float]]],
    start: Node,
    goal: Node,
    heuristic: Callable[[Node, Node], float],
) -> tuple[float, list[Node]] | None:
    """A* graph search; optimality requires an admissible heuristic.

    Edge weights must be finite and non-negative. Reopened nodes are allowed,
    so heuristic consistency is not required, but admissibility is.
    """
    _validate_nonnegative_graph(graph, "A*")
    try:
        h0 = float(heuristic(start, goal))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("启发函数必须返回有限非负数") from exc
    if h0 < 0 or not math.isfinite(h0):
        raise ValueError("启发函数必须返回有限非负数")
    serial = count()
    g_score: dict[Node, float] = {start: 0.0}
    parent: dict[Node, Node | None] = {start: None}
    heap = [(h0, 0.0, next(serial), start)]
    while heap:
        _, current_g, _, node = heappop(heap)
        if current_g != g_score.get(node):
            continue
        if node == goal:
            return current_g, _reconstruct_path(parent, node)
        for neighbor, weight in graph.get(node, ()):
            tentative = current_g + float(weight)
            if not math.isfinite(tentative):
                raise ArithmeticError("A* 路径代价溢出为非有限数")
            if tentative < g_score.get(neighbor, float("inf")):
                try:
                    h = float(heuristic(neighbor, goal))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("启发函数必须返回有限非负数") from exc
                if h < 0 or not math.isfinite(h):
                    raise ValueError("启发函数必须返回有限非负数")
                priority = tentative + h
                if not math.isfinite(priority):
                    raise ArithmeticError("A* 优先级溢出为非有限数")
                g_score[neighbor] = tentative
                parent[neighbor] = node
                heappush(heap, (priority, tentative, next(serial), neighbor))
    return None
