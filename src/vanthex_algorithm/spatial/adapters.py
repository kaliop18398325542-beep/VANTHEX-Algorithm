"""Adapters that translate spatial map outputs into fusion signals."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from vanthex_algorithm.core.fusion import Signal
from .occupancy import GridCell, OccupancyGrid2D


def path_risk_signals(
    grid: OccupancyGrid2D,
    paths: Mapping[str, Sequence[GridCell]],
    *,
    feature: str = "path_occupancy_risk",
    confidence: float = 1.0,
) -> tuple[Signal, ...]:
    """Convert candidate paths into calibrated [0, 1] occupancy-risk signals.

    The resulting value is the mean occupied probability along the path.
    Confidence describes the adapter's evidence quality and must be calibrated
    by the caller; this helper does not estimate sensor uncertainty.
    """
    if not feature:
        raise ValueError("feature must be non-empty")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be within [0, 1]")
    signals = []
    for candidate_id, cells in paths.items():
        if not candidate_id:
            raise ValueError("candidate IDs must be non-empty")
        signals.append(Signal(
            candidate_id=candidate_id,
            feature=feature,
            value=grid.path_risk(list(cells)),
            confidence=confidence,
        ))
    return tuple(signals)
