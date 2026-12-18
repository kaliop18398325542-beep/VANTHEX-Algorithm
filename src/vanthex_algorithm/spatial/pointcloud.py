"""Dependency-free 3-D point-cloud primitives."""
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

def voxel_downsample(points: Iterable[Sequence[float]], voxel_size: float, *,
                     origin: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[Point3D, ...]:
    """Replace each occupied voxel with its point centroid.

    Voxel indices use floor((coordinate-origin)/voxel_size), including
    negative coordinates. Output is deterministic lexicographic key order.
    """
    size = float(voxel_size)
    if not math.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be finite and positive")
    base = _point3d(origin)
    buckets: dict[VoxelKey, list[list[float]]] = defaultdict(lambda: [[], [], []])
    for raw_point in points:
        point = _point3d(raw_point)
        key = tuple(math.floor((point[i] - base[i]) / size) for i in range(3))
        bucket = buckets[key]  # type: ignore[index]
        for axis in range(3):
            bucket[axis].append(point[axis])
    return tuple(
        tuple(math.fsum(buckets[key][axis]) / len(buckets[key][axis]) for axis in range(3))
        for key in sorted(buckets)
    )
