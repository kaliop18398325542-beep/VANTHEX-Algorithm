"""Point-cloud preprocessing primitives."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence


def _point3(point: Sequence[float]) -> tuple[float, float, float]:
    if len(point) != 3:
        raise ValueError("each point must have exactly three coordinates")
    result = tuple(float(value) for value in point)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("point coordinates must be finite")
    return result  # type: ignore[return-value]


def voxel_downsample(
    points: Iterable[Sequence[float]], voxel_size: float
) -> list[tuple[float, float, float]]:
    """Replace each occupied voxel with its centroid, in lexicographic voxel order."""
    size = float(voxel_size)
    if not math.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be finite and positive")
    buckets: dict[tuple[int, int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for raw_point in points:
        point = _point3(raw_point)
        key = tuple(math.floor(value / size) for value in point)
        buckets[key].append(point)
    result = []
    for key in sorted(buckets):
        members = buckets[key]
        result.append(tuple(
            math.fsum(point[axis] for point in members) / len(members)
            for axis in range(3)
        ))
    return result
