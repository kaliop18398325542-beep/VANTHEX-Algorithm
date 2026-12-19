"""Small, dependency-free loss functions with explicit input validation."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _finite_vector(values: Sequence[float], label: str) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} must be a non-empty finite sequence")
    return result


def mean_squared_error(predictions: Sequence[float], targets: Sequence[float]) -> float:
    """Mean squared error for equally sized, non-empty scalar vectors."""
    predicted = _finite_vector(predictions, "predictions")
    expected = _finite_vector(targets, "targets")
    if len(predicted) != len(expected):
        raise ValueError("predictions and targets must have equal length")
    return math.fsum((p - t) ** 2 for p, t in zip(predicted, expected)) / len(predicted)


def cross_entropy_from_logits(logits: Sequence[float], target_index: int) -> float:
    """Stable single-example multiclass cross entropy from unnormalized logits."""
    values = _finite_vector(logits, "logits")
    if not isinstance(target_index, int) or isinstance(target_index, bool):
        raise ValueError("target_index must be an integer")
    if not 0 <= target_index < len(values):
        raise ValueError("target_index is outside the logits range")
    maximum = max(values)
    log_partition = maximum + math.log(math.fsum(math.exp(x - maximum) for x in values))
    return log_partition - values[target_index]
