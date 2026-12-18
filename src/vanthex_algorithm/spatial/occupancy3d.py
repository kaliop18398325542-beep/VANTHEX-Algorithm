"""Sparse 3-D probabilistic occupancy mapping with ray integration."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .pointcloud import Point3D, VoxelKey, _point3d


@dataclass(frozen=True)
class VoxelCell:
    key: VoxelKey
    log_odds: float
    probability: float


class OccupancyMap3D:
    """Sparse log-odds voxel map in a single Cartesian world frame.

    Rays mark traversed voxels free and their endpoints occupied. The map is
    unbounded and sparse; callers are responsible for sensor calibration,
    pose estimation, timestamps, and memory/window management.
    """

    def __init__(self, voxel_size: float = 0.2, *, origin: Sequence[float] = (0, 0, 0),
                 hit_log_odds: float = 0.85, miss_log_odds: float = -0.4,
                 min_log_odds: float = -5.0, max_log_odds: float = 5.0) -> None:
        self.voxel_size = float(voxel_size)
        self.origin = _point3d(origin)
        values = (self.voxel_size, hit_log_odds, miss_log_odds, min_log_odds, max_log_odds)
        if not all(math.isfinite(v) for v in values) or self.voxel_size <= 0:
            raise ValueError("voxel size and log-odds parameters must be finite; voxel size must be positive")
        if not min_log_odds < max_log_odds or not min_log_odds <= 0 <= max_log_odds:
            raise ValueError("log-odds bounds must straddle zero")
        if hit_log_odds <= 0 or miss_log_odds >= 0:
            raise ValueError("hit increment must be positive and miss increment negative")
        self.hit_log_odds = float(hit_log_odds)
        self.miss_log_odds = float(miss_log_odds)
        self.min_log_odds = float(min_log_odds)
        self.max_log_odds = float(max_log_odds)
        self._cells: dict[VoxelKey, float] = {}

    def world_to_key(self, point: Sequence[float]) -> VoxelKey:
        p = _point3d(point)
        return tuple(math.floor((p[i] - self.origin[i]) / self.voxel_size)
                     for i in range(3))  # type: ignore[return-value]

    def key_to_center(self, key: Sequence[int]) -> Point3D:
        if len(key) != 3:
            raise ValueError("voxel key must have three coordinates")
        return tuple(self.origin[i] + (int(key[i]) + 0.5) * self.voxel_size
                     for i in range(3))  # type: ignore[return-value]

    def _update(self, key: VoxelKey, increment: float) -> None:
        value = self._cells.get(key, 0.0) + increment
        value = min(self.max_log_odds, max(self.min_log_odds, value))
        self._cells[key] = value

    def _ray_keys(self, start: Point3D, end: Point3D) -> tuple[VoxelKey, ...]:
        """3-D Amanatides-Woo traversal, including start and end cells."""
        current = list(self.world_to_key(start))
        target = self.world_to_key(end)
        direction = tuple(end[i] - start[i] for i in range(3))
        step = [1 if d > 0 else -1 if d < 0 else 0 for d in direction]
        t_delta = [self.voxel_size / abs(d) if d else math.inf for d in direction]
        t_max = []
        for axis in range(3):
            if step[axis] > 0:
                boundary = self.origin[axis] + (current[axis] + 1) * self.voxel_size
                t_max.append((boundary - start[axis]) / direction[axis])
            elif step[axis] < 0:
                boundary = self.origin[axis] + current[axis] * self.voxel_size
                t_max.append((boundary - start[axis]) / direction[axis])
            else:
                t_max.append(math.inf)
        result = [tuple(current)]
        limit = sum(abs(target[i] - current[i]) for i in range(3)) + 4
        for _ in range(limit):
            if tuple(current) == target:
                break
            smallest = min(t_max)
            # Advance all tied axes to avoid visiting zero-volume edge neighbours.
            for axis in range(3):
                if t_max[axis] <= smallest + 1e-12:
                    current[axis] += step[axis]
                    t_max[axis] += t_delta[axis]
            result.append(tuple(current))
        return tuple(result)

    def integrate_ray(self, sensor_origin: Sequence[float], endpoint: Sequence[float]) -> None:
        start, end = _point3d(sensor_origin), _point3d(endpoint)
        keys = self._ray_keys(start, end)
        for key in keys[:-1]:
            self._update(key, self.miss_log_odds)
        self._update(keys[-1], self.hit_log_odds)

    def integrate_point_cloud(self, sensor_origin: Sequence[float],
                              points: Iterable[Sequence[float]]) -> None:
        origin = _point3d(sensor_origin)
        for point in points:
            self.integrate_ray(origin, point)

    def probability(self, point_or_key: Sequence[float], *, key: bool = False) -> float:
        voxel = tuple(int(v) for v in point_or_key) if key else self.world_to_key(point_or_key)
        log_odds = self._cells.get(voxel, 0.0)
        return 1.0 / (1.0 + math.exp(-log_odds))

    def cell(self, key: Sequence[int]) -> VoxelCell:
        voxel = tuple(int(v) for v in key)
        value = self._cells.get(voxel, 0.0)
        return VoxelCell(voxel, value, 1.0 / (1.0 + math.exp(-value)))  # type: ignore[arg-type]

    def occupied_keys(self, threshold: float = 0.5) -> tuple[VoxelKey, ...]:
        """Return occupied voxel indices in deterministic lexicographic order."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        return tuple(key for key, value in sorted(self._cells.items())
                     if 1.0 / (1.0 + math.exp(-value)) >= threshold)

    def occupied_voxels(self, threshold: float = 0.5) -> tuple[Point3D, ...]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        return tuple(self.key_to_center(key) for key, value in sorted(self._cells.items())
                     if 1.0 / (1.0 + math.exp(-value)) >= threshold)

    def clear(self) -> None:
        self._cells.clear()

    def __len__(self) -> int:
        return len(self._cells)
