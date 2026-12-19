"""Bounding-box geometry and greedy non-maximum suppression baseline."""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Iterable


@dataclass(frozen=True)
class Detection:
    detection_id: str
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    def __post_init__(self) -> None:
        if not self.detection_id or not self.label:
            raise ValueError("detection_id and label must be non-empty")
        values = (self.x1, self.y1, self.x2, self.y2, self.score)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("box coordinates and score must be finite")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("box must have positive width and height")
        if not 0 <= self.score <= 1:
            raise ValueError("score must be within [0, 1]")


def intersection_over_union(left: Detection, right: Detection) -> float:
    """Compute continuous-coordinate IoU; touching edges have zero overlap."""
    x1 = max(left.x1, right.x1)
    y1 = max(left.y1, right.y1)
    x2 = min(left.x2, right.x2)
    y2 = min(left.y2, right.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = (left.x2 - left.x1) * (left.y2 - left.y1)
    right_area = (right.x2 - right.x1) * (right.y2 - right.y1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(
    detections: Iterable[Detection],
    *,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
    class_agnostic: bool = False,
) -> tuple[Detection, ...]:
    """Greedy score-ordered NMS with deterministic tie-breaking."""
    if not math.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be within [0, 1]")
    if not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1:
        raise ValueError("score_threshold must be within [0, 1]")
    candidates = [item for item in detections if item.score >= score_threshold]
    candidates.sort(key=lambda item: (-item.score, item.detection_id))
    kept: list[Detection] = []
    while candidates:
        best = candidates.pop(0)
        kept.append(best)
        remaining = []
        for item in candidates:
            same_class = class_agnostic or item.label == best.label
            if not same_class or intersection_over_union(best, item) <= iou_threshold:
                remaining.append(item)
        candidates = remaining
    return tuple(kept)
