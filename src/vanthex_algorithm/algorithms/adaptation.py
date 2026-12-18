import math
from collections.abc import Mapping


def update_preference_weights(
    weights: Mapping[str, float],
    preferred_features: Mapping[str, float],
    rejected_features: Mapping[str, float],
    *,
    learning_rate: float = 0.05,
    l2: float = 0.001,
    max_abs_weight: float = 10.0,
) -> dict[str, float]:
    """Apply one pairwise logistic-preference update to linear feature weights.

    This is a single explicit scalar-weight update, not neural-network
    training, autonomous learning, or a guarantee of future correctness.
    """
    if learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError("learning_rate 必须是有限正数")
    if l2 < 0 or not math.isfinite(l2):
        raise ValueError("l2 必须是有限非负数")
    if max_abs_weight <= 0 or not math.isfinite(max_abs_weight):
        raise ValueError("max_abs_weight 必须是有限正数")

    keys = sorted(set(weights) | set(preferred_features) | set(rejected_features))
    try:
        current = {key: float(weights.get(key, 0.0)) for key in keys}
        preferred = {key: float(preferred_features.get(key, 0.0)) for key in keys}
        rejected = {key: float(rejected_features.get(key, 0.0)) for key in keys}
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("权重和特征必须为数值") from exc

    if not all(
        math.isfinite(value)
        for values in (current, preferred, rejected)
        for value in values.values()
    ):
        raise ValueError("权重和特征必须为有限数")

    diff = {key: preferred[key] - rejected[key] for key in keys}
    if not all(math.isfinite(value) for value in diff.values()):
        raise ArithmeticError("特征差值溢出为非有限数")
    try:
        margin = math.fsum(current[key] * diff[key] for key in keys)
    except OverflowError as exc:
        raise ArithmeticError("偏好边际值溢出为非有限数") from exc
    if not math.isfinite(margin):
        raise ArithmeticError("偏好边际值溢出为非有限数")

    # Stable sigmoid(-margin).
    if margin >= 0:
        exp_term = math.exp(-min(margin, 745.0))
        gradient_scale = exp_term / (1.0 + exp_term)
    else:
        exp_term = math.exp(max(margin, -745.0))
        gradient_scale = 1.0 / (1.0 + exp_term)

    updated: dict[str, float] = {}
    for key in keys:
        value = current[key] + learning_rate * (
            gradient_scale * diff[key] - l2 * current[key]
        )
        if not math.isfinite(value):
            raise ArithmeticError("偏好权重更新产生非有限值")
        updated[key] = max(-max_abs_weight, min(max_abs_weight, value))
    return updated
