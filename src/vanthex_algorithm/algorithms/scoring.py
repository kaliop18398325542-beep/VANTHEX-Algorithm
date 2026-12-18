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
    return [(v - low) / (high - low) for v in numbers]

def softmax(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Convert scores to a stable probability distribution.

    The output is a normalized mathematical distribution, not a calibrated
    estimate of factual correctness.
    """
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature 必须是有限正数")
    if not scores:
        return []
    values = [float(v) / temperature for v in scores]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("scores 必须全部为有限数")
    peak = max(values)
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps)
    return [v / total for v in exps]
