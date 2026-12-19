from collections.abc import Sequence
import math


def minmax_normalize(values: Sequence[float]) -> list[float]:
    """Scale finite values to [0, 1]; constant input maps to 0.5."""
    if not values:
        return []
    numbers = [float(v) for v in values]
    if not all(math.isfinite(v) for v in numbers):
        raise ValueError("values 必须全部为有限数")
    low, high = min(numbers), max(numbers)
    if high == low:
        return [0.5 for _ in numbers]
    span = high - low
    if math.isfinite(span):
        return [(v - low) / span for v in numbers]
    scale = max(abs(low), abs(high))
    scaled_low, scaled_high = low / scale, high / scale
    span = scaled_high - scaled_low
    return [((v / scale) - scaled_low) / span for v in numbers]


def softmax(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Convert scores to a stable probability distribution.

    The output is a normalized mathematical distribution, not a calibrated
    estimate of factual correctness.
    """
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature 必须是有限正数")
    if not scores:
        return []
    values = [float(v) for v in scores]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("scores 必须全部为有限数")
    peak = max(values)
    shifted = [(v - peak) / temperature for v in values]
    exps = [math.exp(v) if v > -math.inf else 0.0 for v in shifted]
    total = sum(exps)
    return [v / total for v in exps]
