from collections import deque
from collections.abc import Callable, Mapping, Sequence
from heapq import heappop, heappush
from itertools import count
from typing import Hashable, TypeVar

Node = TypeVar("Node", bound=Hashable)

def breadth_first_search(
    graph: Mapping[Node, Sequence[Node]], start: Node, goal: Node
) -> list[Node] | None:
    """Find a shortest path by edge count in an unweighted graph."""
    queue = deque([start])
    parent: dict[Node, Node | None] = {start: None}
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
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

def dijkstra(
    graph: Mapping[Node, Sequence[tuple[Node, float]]],
    start: Node,
    goal: Node,
) -> tuple[float, list[Node]] | None:
    """Return (minimum_cost, path); rejects negative/non-finite edge weights."""
    serial = count()
    distances: dict[Node, float] = {start: 0.0}
    parent: dict[Node, Node | None] = {start: None}
    heap = [(0.0, next(serial), start)]
    while heap:
        distance, _, node = heappop(heap)
        if distance != distances.get(node):
            continue
        if node == goal:
            path = []
            cursor: Node | None = node
            while cursor is not None:
                path.append(cursor)
                cursor = parent[cursor]
            return distance, list(reversed(path))
        for neighbor, weight in graph.get(node, ()):
            cost = float(weight)
            if cost < 0 or not __import__("math").isfinite(cost):
                raise ValueError("Dijkstra 要求边权为有限非负数")
            candidate = distance + cost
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
    """A* graph search. Optimality requires an admissible heuristic."""
    import math
    serial = count()
    h0 = float(heuristic(start, goal))
    if h0 < 0 or not math.isfinite(h0):
        raise ValueError("启发函数必须返回有限非负数")
    g_score: dict[Node, float] = {start: 0.0}
    parent: dict[Node, Node | None] = {start: None}
    heap = [(h0, 0.0, next(serial), start)]
    while heap:
        _, current_g, _, node = heappop(heap)
        if current_g != g_score.get(node):
            continue
        if node == goal:
            path = []
            cursor: Node | None = node
            while cursor is not None:
                path.append(cursor)
                cursor = parent[cursor]
            return current_g, list(reversed(path))
        for neighbor, weight in graph.get(node, ()):
            cost = float(weight)
            if cost < 0 or not math.isfinite(cost):
                raise ValueError("A* 要求边权为有限非负数")
            tentative = current_g + cost
            if tentative < g_score.get(neighbor, float("inf")):
                h = float(heuristic(neighbor, goal))
                if h < 0 or not math.isfinite(h):
                    raise ValueError("启发函数必须返回有限非负数")
                g_score[neighbor] = tentative
                parent[neighbor] = node
                heappush(heap, (tentative + h, tentative, next(serial), neighbor))
    return None
