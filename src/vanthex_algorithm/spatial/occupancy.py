"""Lightweight 2-D occupancy-grid mapping primitives.

This module implements a deterministic log-odds occupancy grid and ray updates.
It is a mapping primitive, not a complete SLAM system: pose estimation,
sensor calibration, time synchronization, and loop closure are external.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GridCell:
    x: int
    y: int


class OccupancyGrid2D:
    """Bounded 2-D occupancy grid using clamped log-odds evidence updates."""

    def __init__(
        self,
        width: int,
        height: int,
        resolution: float,
        *,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        prior_probability: float = 0.5,
        hit_probability: float = 0.70,
        miss_probability: float = 0.40,
        minimum_probability: float = 0.02,
        maximum_probability: float = 0.98,
    ) -> None:
        if (isinstance(width, bool) or isinstance(height, bool)
                or not isinstance(width, int) or not isinstance(height, int)):
            raise ValueError("width and height must be integers")
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        numeric = (resolution, origin_x, origin_y, prior_probability,
                   hit_probability, miss_probability, minimum_probability,
                   maximum_probability)
        if any(not math.isfinite(value) for value in numeric):
            raise ValueError("grid parameters must be finite")
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        if not 0 < minimum_probability < prior_probability < maximum_probability < 1:
            raise ValueError("probabilities must satisfy min < prior < max within (0, 1)")
        if not 0 < miss_probability < 0.5 < hit_probability < 1:
            raise ValueError("miss_probability must be below 0.5 and hit_probability above 0.5")

        self.width = width
        self.height = height
        self.resolution = float(resolution)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self._prior = self._logit(prior_probability)
        self._hit = self._logit(hit_probability)
        self._miss = self._logit(miss_probability)
        self._minimum = self._logit(minimum_probability)
        self._maximum = self._logit(maximum_probability)
        self._cells = [[self._prior for _ in range(width)] for _ in range(height)]

    @staticmethod
    def _logit(probability: float) -> float:
        return math.log(probability / (1.0 - probability))

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def contains(self, cell: GridCell) -> bool:
        return 0 <= cell.x < self.width and 0 <= cell.y < self.height

    def world_to_grid(self, x: float, y: float) -> GridCell:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("world coordinates must be finite")
        return GridCell(
            math.floor((x - self.origin_x) / self.resolution),
            math.floor((y - self.origin_y) / self.resolution),
        )

    def grid_to_world(self, cell: GridCell, *, center: bool = True) -> tuple[float, float]:
        if not self.contains(cell):
            raise IndexError("grid cell is outside map bounds")
        offset = 0.5 if center else 0.0
        return (
            self.origin_x + (cell.x + offset) * self.resolution,
            self.origin_y + (cell.y + offset) * self.resolution,
        )

    def probability(self, cell: GridCell) -> float:
        if not self.contains(cell):
            raise IndexError("grid cell is outside map bounds")
        return self._sigmoid(self._cells[cell.y][cell.x])

    def update(self, cell: GridCell, *, occupied: bool) -> None:
        if not self.contains(cell):
            raise IndexError("grid cell is outside map bounds")
        increment = self._hit if occupied else self._miss
        self._cells[cell.y][cell.x] = min(
            self._maximum, max(self._minimum, self._cells[cell.y][cell.x] + increment)
        )

    @staticmethod
    def _bresenham(start: GridCell, end: GridCell) -> list[GridCell]:
        x0, y0, x1, y1 = start.x, start.y, end.x, end.y
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        error = dx - dy
        cells: list[GridCell] = []
        while True:
            cells.append(GridCell(x0, y0))
            if x0 == x1 and y0 == y1:
                break
            doubled = 2 * error
            if doubled > -dy:
                error -= dy
                x0 += sx
            if doubled < dx:
                error += dx
                y0 += sy
        return cells

    def update_ray(
        self,
        origin: tuple[float, float],
        endpoint: tuple[float, float],
        *,
        hit: bool = True,
    ) -> tuple[GridCell, ...]:
        """Mark traversed cells free and, for a hit, the in-bounds endpoint occupied.

        Rays are clipped by stopping at the first cell outside the map. The
        sensor origin must be inside the map. If the endpoint is outside, all
        traversed in-bounds cells are treated as free and no occupied endpoint
        is written.
        """
        start = self.world_to_grid(*origin)
        finish = self.world_to_grid(*endpoint)
        if not self.contains(start):
            raise ValueError("ray origin must be inside map bounds")
        ray = self._bresenham(start, finish)
        updated: list[GridCell] = []
        endpoint_inside = self.contains(finish)
        free_cells = ray[:-1] if hit and endpoint_inside else ray
        for cell in free_cells:
            if self.contains(cell):
                self.update(cell, occupied=False)
                updated.append(cell)
            else:
                break
        if hit and endpoint_inside:
            self.update(finish, occupied=True)
            updated.append(finish)
        return tuple(updated)

    def path_risk(self, cells: tuple[GridCell, ...] | list[GridCell]) -> float:
        """Return mean occupancy probability along a non-empty path."""
        if not cells:
            raise ValueError("path must contain at least one cell")
        probabilities = [self.probability(cell) for cell in cells]
        return sum(probabilities) / len(probabilities)

    def reset(self) -> None:
        for row in self._cells:
            for x in range(self.width):
                row[x] = self._prior
