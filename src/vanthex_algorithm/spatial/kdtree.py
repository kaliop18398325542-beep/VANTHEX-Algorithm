"""Deterministic dependency-free 3-D KD-tree for exact nearest-neighbour queries."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from .pointcloud import Point3D, _point3d


class KDTree3D:
    """Balanced static KD-tree; queries return exact Euclidean nearest neighbours.

    Equal-distance ties are resolved by the original input index. The tree is
    immutable after construction, making it suitable for reusing one target
    cloud across all ICP iterations.
    """

    def __init__(self, points: Iterable[Sequence[float]]) -> None:
        cloud = tuple(_point3d(point) for point in points)
        if not cloud:
            raise ValueError("point cloud must not be empty")
        self._points = cloud
        self._root = self._build(tuple(range(len(cloud))), 0)

    def _build(self, indices: tuple[int, ...], depth: int):
        if not indices:
            return None
        axis = depth % 3
        ordered = sorted(indices, key=lambda i: (self._points[i][axis], i))
        middle = len(ordered) // 2
        return (
            ordered[middle],
            axis,
            self._build(tuple(ordered[:middle]), depth + 1),
            self._build(tuple(ordered[middle + 1:]), depth + 1),
        )

    def query(self, point: Sequence[float]) -> tuple[int, Point3D, float]:
        query = _point3d(point)
        best_index = -1
        best_sq = math.inf

        def visit(node) -> None:
            nonlocal best_index, best_sq
            if node is None:
                return
            index, axis, left, right = node
            candidate = self._points[index]
            distance_sq = sum((query[i] - candidate[i]) ** 2 for i in range(3))
            if distance_sq < best_sq or (distance_sq == best_sq and
                                         (best_index < 0 or index < best_index)):
                best_index, best_sq = index, distance_sq
            delta = query[axis] - candidate[axis]
            near, far = (left, right) if delta <= 0 else (right, left)
            visit(near)
            if delta * delta <= best_sq:
                visit(far)

        visit(self._root)
        return best_index, self._points[best_index], math.sqrt(best_sq)

    def __len__(self) -> int:
        return len(self._points)
