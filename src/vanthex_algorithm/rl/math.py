"""Pure-Python reference implementations of common PPO/GAE calculations."""
from __future__ import annotations
import math
from collections.abc import Sequence

def _finite_sequence(name: str, values: Sequence[float]) -> list[float]:
    result = [float(v) for v in values]
    if any(not math.isfinite(v) for v in result):
        raise ValueError(f"{name} must contain only finite values")
    return result

def generalized_advantage_estimation(rewards: Sequence[float], values: Sequence[float], *,
    gamma: float = 0.99, gae_lambda: float = 0.95, bootstrap_value: float = 0.0,
    terminals: Sequence[bool] | None = None) -> tuple[list[float], list[float]]:
    """Return advantages and value targets for one trajectory."""
    r, v = _finite_sequence("rewards", rewards), _finite_sequence("values", values)
    if len(r) != len(v):
        raise ValueError("rewards and values must have equal lengths")
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gamma and gae_lambda must be within [0, 1]")
    if not math.isfinite(bootstrap_value):
        raise ValueError("bootstrap_value must be finite")
    done = list(terminals) if terminals is not None else [False] * len(r)
    if len(done) != len(r) or any(type(flag) is not bool for flag in done):
        raise ValueError("terminals must contain one bool per reward")
    advantages, next_advantage = [0.0] * len(r), 0.0
    next_value = float(bootstrap_value)
    for i in range(len(r) - 1, -1, -1):
        mask = 0.0 if done[i] else 1.0
        delta = r[i] + gamma * next_value * mask - v[i]
        next_advantage = delta + gamma * gae_lambda * mask * next_advantage
        advantages[i], next_value = next_advantage, v[i]
    return advantages, [a + value for a, value in zip(advantages, v)]

def normalize_advantages(advantages: Sequence[float], *, epsilon: float = 1e-8) -> list[float]:
    """Normalize using population variance; constant inputs map to zero."""
    xs = _finite_sequence("advantages", advantages)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not xs:
        return []
    mean = math.fsum(xs) / len(xs)
    variance = math.fsum((x - mean) ** 2 for x in xs) / len(xs)
    scale = math.sqrt(variance)
    if scale <= epsilon:
        return [0.0] * len(xs)
    return [(x - mean) / (scale + epsilon) for x in xs]

def ppo_clipped_objective(new_log_probs: Sequence[float], old_log_probs: Sequence[float],
    advantages: Sequence[float], *, clip_epsilon: float = 0.2) -> float:
    """Mean PPO clipped surrogate objective, to be maximized."""
    new, old, adv = (_finite_sequence(n, x) for n, x in (
        ("new_log_probs", new_log_probs), ("old_log_probs", old_log_probs), ("advantages", advantages)))
    if not (len(new) == len(old) == len(adv)):
        raise ValueError("log-probability and advantage sequences must have equal lengths")
    if not math.isfinite(clip_epsilon) or not 0.0 <= clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be finite and within [0, 1)")
    if not adv:
        return 0.0
    terms = []
    for new_lp, old_lp, advantage in zip(new, old, adv):
        ratio = math.exp(max(-60.0, min(60.0, new_lp - old_lp)))
        clipped = min(1.0 + clip_epsilon, max(1.0 - clip_epsilon, ratio))
        terms.append(min(ratio * advantage, clipped * advantage))
    return math.fsum(terms) / len(terms)
