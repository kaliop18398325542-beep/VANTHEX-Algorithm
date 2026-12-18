from collections.abc import Mapping, Sequence, Iterable
import math
from typing import Hashable, TypeVar

Node = TypeVar("Node", bound=Hashable)


def _weighted_nodes(
    graph: Mapping[Node, Sequence[tuple[Node, float]]],
    *,
    allow_negative: bool,
) -> tuple[list[Node], dict[Node, list[tuple[Node, float]]]]:
    nodes = list(graph)
    seen = set(nodes)
    normalized: dict[Node, list[tuple[Node, float]]] = {}
    for source, edges in graph.items():
        normalized_edges: list[tuple[Node, float]] = []
        for edge in edges:
            try:
                target, raw_weight = edge
                weight = float(raw_weight)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("每条边必须是 (neighbor, numeric_weight)") from exc
            if not math.isfinite(weight):
                raise ValueError("边权必须为有限数")
            if not allow_negative and weight < 0:
                raise ValueError("该算法不允许负边权")
            normalized_edges.append((target, weight))
            if target not in seen:
                seen.add(target)
                nodes.append(target)
        normalized[source] = normalized_edges
    return nodes, normalized


def depth_first_search(
    graph: Mapping[Node, Sequence[Node]], start: Node, goal: Node
) -> list[Node] | None:
    """Return one path found by iterative DFS; not necessarily shortest."""
    stack = [start]
    parent: dict[Node, Node | None] = {start: None}
    while stack:
        node = stack.pop()
        if node == goal:
            path: list[Node] = []
            cursor: Node | None = node
            while cursor is not None:
                path.append(cursor)
                cursor = parent[cursor]
            return list(reversed(path))
        for neighbor in reversed(graph.get(node, ())):
            if neighbor not in parent:
                parent[neighbor] = node
                stack.append(neighbor)
    return None


def bellman_ford(
    graph: Mapping[Node, Sequence[tuple[Node, float]]],
    start: Node,
    goal: Node,
) -> tuple[float, list[Node]] | None:
    """Shortest path with finite negative edges; raises on reachable negative cycles."""
    nodes, edges = _weighted_nodes(graph, allow_negative=True)
    if start not in set(nodes):
        nodes.append(start)
    distances = {node: float("inf") for node in nodes}
    parent: dict[Node, Node | None] = {start: None}
    distances[start] = 0.0

    for _ in range(max(0, len(nodes) - 1)):
        changed = False
        for source in nodes:
            base = distances[source]
            if math.isinf(base):
                continue
            for target, weight in edges.get(source, ()):
                candidate = base + weight
                if not math.isfinite(candidate):
                    raise ArithmeticError("Bellman-Ford 路径代价溢出")
                if candidate < distances[target]:
                    distances[target] = candidate
                    parent[target] = source
                    changed = True
        if not changed:
            break

    for source in nodes:
        base = distances[source]
        if math.isinf(base):
            continue
        for target, weight in edges.get(source, ()):
            if base + weight < distances[target]:
                raise ValueError("源点可达负权环，最短路径不存在")

    if goal not in distances or math.isinf(distances[goal]):
        return None
    path: list[Node] = []
    cursor: Node | None = goal
    while cursor is not None:
        path.append(cursor)
        cursor = parent[cursor]
    return distances[goal], list(reversed(path))


def floyd_warshall(
    graph: Mapping[Node, Sequence[tuple[Node, float]]],
) -> dict[Node, dict[Node, float]]:
    """All-pairs shortest distances; supports negative edges but not negative cycles."""
    nodes, edges = _weighted_nodes(graph, allow_negative=True)
    index = {node: position for position, node in enumerate(nodes)}
    size = len(nodes)
    distances = [[float("inf")] * size for _ in range(size)]
    for i in range(size):
        distances[i][i] = 0.0
    for source, outgoing in edges.items():
        i = index[source]
        for target, weight in outgoing:
            j = index[target]
            distances[i][j] = min(distances[i][j], weight)

    for middle in range(size):
        for source in range(size):
            left = distances[source][middle]
            if math.isinf(left):
                continue
            for target in range(size):
                right = distances[middle][target]
                if math.isinf(right):
                    continue
                candidate = left + right
                if not math.isfinite(candidate):
                    raise ArithmeticError("Floyd-Warshall 路径代价溢出")
                if candidate < distances[source][target]:
                    distances[source][target] = candidate

    if any(distances[i][i] < 0 for i in range(size)):
        raise ValueError("图中存在负权环")
    return {
        source: {target: distances[i][j] for j, target in enumerate(nodes)}
        for i, source in enumerate(nodes)
    }


class UnionFind:
    """Disjoint-set union with path compression and union by size."""

    def __init__(self, items: Iterable[Node] = ()):
        self._parent: dict[Node, Node] = {}
        self._size: dict[Node, int] = {}
        self._components = 0
        for item in items:
            self.add(item)

    def add(self, item: Node) -> None:
        if item not in self._parent:
            self._parent[item] = item
            self._size[item] = 1
            self._components += 1

    def find(self, item: Node) -> Node:
        if item not in self._parent:
            raise KeyError(f"未知元素: {item}")
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != item:
            parent = self._parent[item]
            self._parent[item] = root
            item = parent
        return root

    def union(self, left: Node, right: Node) -> bool:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return False
        if self._size[root_left] < self._size[root_right]:
            root_left, root_right = root_right, root_left
        self._parent[root_right] = root_left
        self._size[root_left] += self._size[root_right]
        del self._size[root_right]
        self._components -= 1
        return True

    def connected(self, left: Node, right: Node) -> bool:
        return self.find(left) == self.find(right)

    def component_size(self, item: Node) -> int:
        return self._size[self.find(item)]

    @property
    def component_count(self) -> int:
        return self._components
