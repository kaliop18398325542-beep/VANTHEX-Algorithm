"""Framework-independent numerical primitives for model training.

This module operates on flat parameter/gradient vectors. It is a foundation
for optimizer and loss implementations, not an automatic-differentiation
engine or a complete neural-network framework.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Sequence


Vector = Sequence[float]


def _finite_vector(values: Vector, name: str) -> tuple[float, ...]:
    result = tuple(float(x) for x in values)
    if not result:
        raise ValueError(f"{name} must not be empty")
    if not all(math.isfinite(x) for x in result):
        raise ValueError(f"{name} must contain only finite values")
    return result


def softmax(logits: Vector) -> tuple[float, ...]:
    """Numerically stable softmax over one categorical logit vector."""
    values = _finite_vector(logits, "logits")
    peak = max(values)
    exps = tuple(math.exp(x - peak) for x in values)
    total = sum(exps)
    return tuple(x / total for x in exps)


def cross_entropy_from_logits(logits: Vector, target: int, *,
                              label_smoothing: float = 0.0) -> float:
    """Categorical cross-entropy for one example, computed from logits."""
    values = _finite_vector(logits, "logits")
    if not isinstance(target, int) or isinstance(target, bool) or not 0 <= target < len(values):
        raise ValueError("target index is outside logits")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    peak = max(values)
    log_partition = peak + math.log(sum(math.exp(x - peak) for x in values))
    smooth_target = label_smoothing / len(values)
    target_probability = (1.0 - label_smoothing) + smooth_target
    return log_partition - sum(
        (target_probability if i == target else smooth_target) * value
        for i, value in enumerate(values)
    )


def mean_squared_error(predictions: Vector, targets: Vector) -> float:
    """Mean squared error for equally sized, non-empty vectors."""
    pred = _finite_vector(predictions, "predictions")
    truth = _finite_vector(targets, "targets")
    if len(pred) != len(truth):
        raise ValueError("predictions and targets must have equal length")
    return sum((a - b) ** 2 for a, b in zip(pred, truth)) / len(pred)


def clip_grad_norm(gradients: Vector, max_norm: float) -> tuple[tuple[float, ...], float]:
    """Clip an L2 gradient norm; return (clipped gradients, original norm)."""
    grad = _finite_vector(gradients, "gradients")
    if not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_norm must be finite and positive")
    norm = math.sqrt(sum(x * x for x in grad))
    if norm <= max_norm or norm == 0.0:
        return grad, norm
    scale = max_norm / norm
    return tuple(x * scale for x in grad), norm


@dataclass
class SGD:
    """Plain SGD with optional momentum and decoupled weight decay."""
    learning_rate: float = 0.01
    momentum: float = 0.0
    weight_decay: float = 0.0
    _velocity: tuple[float, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")

    def step(self, parameters: Vector, gradients: Vector) -> tuple[float, ...]:
        params = _finite_vector(parameters, "parameters")
        grad = _finite_vector(gradients, "gradients")
        if len(params) != len(grad):
            raise ValueError("parameters and gradients must have equal length")
        if self._velocity and len(self._velocity) != len(params):
            raise ValueError("parameter size changed; reset optimizer state")
        velocity = self._velocity or (0.0,) * len(params)
        next_velocity = tuple(self.momentum * v + g for v, g in zip(velocity, grad))
        updated = tuple(
            p - self.learning_rate * (v + self.weight_decay * p)
            for p, v in zip(params, next_velocity)
        )
        if not all(math.isfinite(x) for x in updated):
            raise FloatingPointError("optimizer produced non-finite parameters")
        self._velocity = next_velocity
        return updated


@dataclass
class Adam:
    """Adam optimizer with bias correction and decoupled weight decay."""
    learning_rate: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.0
    _step_count: int = field(default=0, init=False, repr=False)
    _first: tuple[float, ...] = field(default=(), init=False, repr=False)
    _second: tuple[float, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")

    def step(self, parameters: Vector, gradients: Vector) -> tuple[float, ...]:
        params = _finite_vector(parameters, "parameters")
        grad = _finite_vector(gradients, "gradients")
        if len(params) != len(grad):
            raise ValueError("parameters and gradients must have equal length")
        if self._first and len(self._first) != len(params):
            raise ValueError("parameter size changed; reset optimizer state")
        first = self._first or (0.0,) * len(params)
        second = self._second or (0.0,) * len(params)
        # Stage the complete update before committing optimizer state. A
        # numerical failure must not consume a step or corrupt the moments.
        next_step = self._step_count + 1
        first = tuple(self.beta1 * m + (1.0 - self.beta1) * g
                      for m, g in zip(first, grad))
        second = tuple(self.beta2 * v + (1.0 - self.beta2) * (g * g)
                       for v, g in zip(second, grad))
        correction1 = 1.0 - self.beta1 ** next_step
        correction2 = 1.0 - self.beta2 ** next_step
        updated = tuple(
            p - self.learning_rate * (
                (m / correction1) / (math.sqrt(v / correction2) + self.epsilon)
                + self.weight_decay * p
            )
            for p, m, v in zip(params, first, second)
        )
        if not all(math.isfinite(x) for x in updated):
            raise FloatingPointError("optimizer produced non-finite parameters")
        self._step_count = next_step
        self._first, self._second = first, second
        return updated

    def reset(self) -> None:
        """Clear moments and step counter, e.g. after replacing parameters."""
        self._step_count = 0
        self._first = ()
        self._second = ()


def linear_warmup_cosine(step: int, total_steps: int, *,
                         warmup_steps: int = 0, peak_lr: float = 1.0,
                         minimum_lr: float = 0.0) -> float:
    """Linear warmup followed by cosine decay, clamped to the training horizon."""
    if total_steps <= 0 or not 0 <= warmup_steps < total_steps:
        raise ValueError("require total_steps > 0 and 0 <= warmup_steps < total_steps")
    if step < 0:
        raise ValueError("step must be non-negative")
    if not math.isfinite(peak_lr) or not math.isfinite(minimum_lr):
        raise ValueError("learning rates must be finite")
    if peak_lr <= 0 or minimum_lr < 0 or minimum_lr > peak_lr:
        raise ValueError("require peak_lr > 0 and 0 <= minimum_lr <= peak_lr")
    current = min(step, total_steps)
    if warmup_steps and current < warmup_steps:
        return peak_lr * current / warmup_steps
    decay_steps = total_steps - warmup_steps
    progress = min(1.0, (current - warmup_steps) / decay_steps)
    return minimum_lr + 0.5 * (peak_lr - minimum_lr) * (1.0 + math.cos(math.pi * progress))


@dataclass
class WarmupCosineScheduler:
    """Stateful linear-warmup/cosine-decay learning-rate scheduler."""

    total_steps: int
    warmup_steps: int = 0
    peak_lr: float = 0.001
    minimum_lr: float = 0.0
    step_count: int = 0
    last_lr: float | None = field(default=None, init=False)

    FORMAT = "vanthex-warmup-cosine-v1"

    def __post_init__(self) -> None:
        # Reuse the stateless helper for a single canonical validation path.
        linear_warmup_cosine(
            0, self.total_steps, warmup_steps=self.warmup_steps,
            peak_lr=self.peak_lr, minimum_lr=self.minimum_lr,
        )
        if not isinstance(self.step_count, int) or isinstance(self.step_count, bool) or self.step_count < 0:
            raise ValueError("step_count must be a non-negative integer")

    def step(self) -> float:
        """Return and record the learning rate for the next optimizer update."""
        rate = linear_warmup_cosine(
            self.step_count, self.total_steps,
            warmup_steps=self.warmup_steps, peak_lr=self.peak_lr,
            minimum_lr=self.minimum_lr,
        )
        self.step_count += 1
        self.last_lr = rate
        return rate

    def state_dict(self) -> dict[str, object]:
        return {
            "format": self.FORMAT,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "peak_lr": self.peak_lr,
            "minimum_lr": self.minimum_lr,
            "step_count": self.step_count,
            "last_lr": self.last_lr,
        }

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("invalid warmup-cosine scheduler state fields")
        config = ("format", "total_steps", "warmup_steps", "peak_lr", "minimum_lr")
        if any(state[key] != expected[key] for key in config):
            raise ValueError("warmup-cosine scheduler configuration mismatch")
        count = state["step_count"]
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("scheduler step_count must be a non-negative integer")
        last = state["last_lr"]
        if count == 0:
            if last is not None:
                raise ValueError("scheduler last_lr must be null before the first step")
        else:
            if not isinstance(last, (int, float)) or isinstance(last, bool) or not math.isfinite(float(last)):
                raise ValueError("scheduler last_lr must be finite after stepping")
            expected_last = linear_warmup_cosine(
                count - 1, self.total_steps, warmup_steps=self.warmup_steps,
                peak_lr=self.peak_lr, minimum_lr=self.minimum_lr,
            )
            if float(last) != expected_last:
                raise ValueError("scheduler last_lr does not match step_count")
        self.step_count = count
        self.last_lr = None if last is None else float(last)
