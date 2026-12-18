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
    """One pairwise logistic-preference update for a linear scoring policy.

    This updates explicit scalar feature weights from one labeled comparison.
    It is not neural-network training, autonomous learning, or a guarantee
    that future decisions are correct.
    """
    if learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError("learning_rate 必须是有限正数")
    if l2 < 0 or not math.isfinite(l2):
        raise ValueError("l2 必须是有限非负数")
    if max_abs_weight <= 0 or not math.isfinite(max_abs_weight):
        raise ValueError("max_abs_weight 必须是有限正数")
    keys = set(weights) | set(preferred_features) | set(rejected_features)
    current = {k: float(weights.get(k, 0.0)) for k in keys}
    diff = {
        k: float(preferred_features.get(k, 0.0))
           - float(rejected_features.get(k, 0.0))
        for k in keys
    }
    if not all(math.isfinite(v) for v in list(current.values()) + list(diff.values())):
        raise ValueError("权重和特征必须为有限数")
    margin = sum(current[k] * diff[k] for k in keys)
    # Numerically stable sigmoid(-margin).
    if margin >= 0:
        exp_term = math.exp(-min(margin, 700.0))
        gradient_scale = exp_term / (1.0 + exp_term)
    else:
        exp_term = math.exp(max(margin, -700.0))
        gradient_scale = 1.0 / (1.0 + exp_term)
    updated = {}
    for key in keys:
        value = current[key] + learning_rate * (
            gradient_scale * diff[key] - l2 * current[key]
        )
        updated[key] = max(-max_abs_weight, min(max_abs_weight, value))
    return updated
