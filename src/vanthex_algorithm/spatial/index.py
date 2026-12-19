"""Exact balanced KD-tree for 3D nearest-neighbor queries."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from collections.abc import Iterable, Sequence


Point3 = tuple[float, float, float]


def _point3(point: Sequence[float], label: str) -> Point3:
    if len(point) != 3:
        raise ValueError(f"{label} must contain exactly three coordinates")
    result = tuple(float(value) for value in point)
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} coordinates must be finite")
    return result  # type: ignore[return-value]


@dataclass(frozen=True)
class _Node:
    point: Point3
    index: int
    axis: int
    left: "_Node | None" = None
    right: "_Node | None" = None


class KDTree3D:
    """Balanced 3D KD-tree; query returns (original_index, squared_distance)."""

    def __init__(self, points: Iterable[Sequence[float]]) -> None:
        self._points = [_point3(point, "point") for point in points]

        def build(indices: list[int], depth: int = 0) -> _Node | None:
            if not indices:
                return None
            axis = depth % 3
            indices.sort(key=lambda idx: (self._points[idx][axis], idx))
            middle = len(indices) // 2
            index = indices[middle]
            return _Node(
                self._points[index],
                index,
                axis,
                build(indices[:middle], depth + 1),
                build(indices[middle + 1 :], depth + 1),
            )

        self._root = build(list(range(len(self._points))))

    def __len__(self) -> int:
        return len(self._points)

    def query(
        self, target: Sequence[float], k: int = 1
    ) -> list[tuple[int, float]]:
        """Return up to k exact nearest points sorted by (squared distance, index)."""
        query_point = _point3(target, "target")
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        if self._root is None:
            return []
        heap: list[tuple[float, int]] = []

        def visit(node: _Node | None) -> None:
            if node is None:
                return
            distance = math.fsum(
                (node.point[axis] - query_point[axis]) ** 2 for axis in range(3)
            )
            candidate = (-distance, -node.index)
            if len(heap) < min(k, len(self._points)):
                heapq.heappush(heap, candidate)
            elif candidate > heap[0]:
                heapq.heapreplace(heap, candidate)

            delta = query_point[node.axis] - node.point[node.axis]
            near, far = (node.left, node.right) if delta < 0 else (node.right, node.left)
            visit(near)
            worst = -heap[0][0] if heap else math.inf
            if len(heap) < min(k, len(self._points)) or delta * delta <= worst:
                visit(far)

        visit(self._root)
        return sorted(
            [(-negative_index, -negative_distance) for negative_distance, negative_index in heap],
            key=lambda item: (item[1], item[0]),
        )
