"""Vision/video detection adapters for the fusion core."""
from __future__ import annotations

from collections.abc import Sequence

from vanthex_algorithm.core.fusion import Signal
from .nms import Detection


def detection_signals(
    detections: Sequence[Detection],
    *,
    feature: str = "detection_confidence",
    confidence: float = 1.0,
) -> tuple[Signal, ...]:
    """Map each retained detection score to a higher-is-better feature value."""
    if not feature:
        raise ValueError("feature must be non-empty")
    if not 0 <= confidence <= 1:
        raise ValueError("adapter confidence must be within [0, 1]")
    return tuple(
        Signal(item.detection_id, feature, item.score, confidence)
        for item in detections
    )
