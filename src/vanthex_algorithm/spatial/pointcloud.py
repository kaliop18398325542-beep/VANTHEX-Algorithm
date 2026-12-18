"""Dependency-free 3-D point-cloud primitives.

Coordinates are expressed in one caller-defined Cartesian frame. This module
does not estimate transforms, register scans, or attach sensor timestamps.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable, Sequence

Point3D = tuple[float, float, float]
VoxelKey = tuple[int, int, int]


def _point3d(point: Sequence[float]) -> Point3D:
    if len(point) != 3:
        raise ValueError("each point must contain exactly three coordinates")
    values = tuple(float(value) for value in point)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("point coordinates must be finite")
    return values  # type: ignore[return-value]


def voxel_downsample(
    points: Iterable[Sequence[float]],
    voxel_size: float,
    *,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[Point3D, ...]:
    """Replace each occupied voxel with its point centroid.

    Voxel indices use floor((coordinate - origin) / voxel_size), including
    for negative coordinates. Output order is deterministic lexicographic
    voxel-key order. Empty input returns an empty tuple.
    """
    size = float(voxel_size)
    if not math.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be finite and positive")
    base = _point3d(origin)

    sums: dict[VoxelKey, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for raw_point in points:
        point = _point3d(raw_point)
        key = tuple(math.floor((point[i] - base[i]) / size) for i in range(3))
        bucket = sums[key]  # type: ignore[index]
        bucket[0] += point[0]
        bucket[1] += point[1]
        bucket[2] += point[2]
        bucket[3] += 1.0

    result = []
    for key in sorted(sums):
        sx, sy, sz, count = sums[key]
        result.append((sx / count, sy / count, sz / count))
    return tuple(result)
