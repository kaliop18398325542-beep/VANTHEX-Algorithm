"""Sparse 3D occupancy grid using clamped log-odds updates."""

from __future__ import annotations

import math
from collections.abc import Sequence


class OccupancyGrid3D:
    """Sparse log-odds grid; absent cells have the configured prior probability."""

    def __init__(
        self,
        resolution: float,
        *,
        prior_probability: float = 0.5,
        minimum_log_odds: float = -5.0,
        maximum_log_odds: float = 5.0,
        occupied_threshold: float = 0.5,
    ) -> None:
        self.resolution = float(resolution)
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("resolution must be finite and positive")
        for name, value in (
            ("prior_probability", prior_probability),
            ("occupied_threshold", occupied_threshold),
        ):
            if not 0 < value < 1:
                raise ValueError(f"{name} must be between 0 and 1")
        self.minimum_log_odds = float(minimum_log_odds)
        self.maximum_log_odds = float(maximum_log_odds)
        if (
            not math.isfinite(self.minimum_log_odds)
            or not math.isfinite(self.maximum_log_odds)
            or self.minimum_log_odds >= self.maximum_log_odds
        ):
            raise ValueError("log-odds bounds must be finite and increasing")
        self.prior_probability = float(prior_probability)
        self.occupied_threshold = float(occupied_threshold)
        self._prior = self._logit(self.prior_probability)
        self._cells: dict[tuple[int, int, int], float] = {}

    @staticmethod
    def _logit(probability: float) -> float:
        return math.log(probability / (1 - probability))

    @staticmethod
    def _coordinate(point: Sequence[float]) -> tuple[float, float, float]:
        if len(point) != 3:
            raise ValueError("point must contain exactly three coordinates")
        values = tuple(float(value) for value in point)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("point coordinates must be finite")
        return values  # type: ignore[return-value]

    def cell_index(self, point: Sequence[float]) -> tuple[int, int, int]:
        return tuple(math.floor(value / self.resolution) for value in self._coordinate(point))

    def update(self, point: Sequence[float], observed_probability: float) -> tuple[int, int, int]:
        """Fuse an independent occupancy probability observation into one cell."""
        probability = float(observed_probability)
        if not math.isfinite(probability) or not 0 < probability < 1:
            raise ValueError("observed_probability must be strictly between 0 and 1")
        index = self.cell_index(point)
        updated = self._cells.get(index, self._prior) + self._logit(probability) - self._prior
        self._cells[index] = min(
            self.maximum_log_odds, max(self.minimum_log_odds, updated)
        )
        return index

    def probability(self, point: Sequence[float]) -> float:
        odds = self._cells.get(self.cell_index(point), self._prior)
        return 1.0 / (1.0 + math.exp(-odds))

    def is_occupied(self, point: Sequence[float]) -> bool:
        return self.probability(point) >= self.occupied_threshold

    @property
    def observed_cell_count(self) -> int:
        return len(self._cells)
