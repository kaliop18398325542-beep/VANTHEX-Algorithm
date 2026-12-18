"""Dependency-free vector optimizers; model/autograd integration is backend-owned."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from collections.abc import Sequence


def _vector(values: Sequence[float], label: str) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} must be a non-empty finite sequence")
    return result


def _positive(value: float, label: str, *, allow_zero: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        raise ValueError(f"{label} must be finite and {'non-negative' if allow_zero else 'positive'}")
    return result


def clip_grad_norm(gradients: Sequence[float], max_norm: float) -> tuple[list[float], float]:
    """Clip a flat gradient vector by its global L2 norm; return (gradient, original_norm)."""
    grad = _vector(gradients, "gradients")
    limit = _positive(max_norm, "max_norm")
    norm = math.sqrt(math.fsum(value * value for value in grad))
    if not math.isfinite(norm):
        raise ArithmeticError("gradient norm overflow")
    if norm > limit:
        scale = limit / norm
        grad = [value * scale for value in grad]
    return grad, norm


@dataclass(frozen=True)
class SGD:
    learning_rate: float = 0.01
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        _positive(self.learning_rate, "learning_rate")
        _positive(self.weight_decay, "weight_decay", allow_zero=True)

    def step(self, parameters: Sequence[float], gradients: Sequence[float]) -> list[float]:
        params, grad = _vector(parameters, "parameters"), _vector(gradients, "gradients")
        if len(params) != len(grad):
            raise ValueError("parameters and gradients must have equal length")
        updated = [
            p - self.learning_rate * (g + self.weight_decay * p)
            for p, g in zip(params, grad)
        ]
        if not all(math.isfinite(value) for value in updated):
            raise ArithmeticError("SGD produced non-finite parameters")
        return updated


@dataclass
class AdamWState:
    step: int = 0
    first_moment: list[float] = field(default_factory=list)
    second_moment: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class AdamW:
    learning_rate: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.01

    def __post_init__(self) -> None:
        _positive(self.learning_rate, "learning_rate")
        _positive(self.epsilon, "epsilon")
        _positive(self.weight_decay, "weight_decay", allow_zero=True)
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("beta1 and beta2 must be in [0, 1)")

    def step(
        self,
        parameters: Sequence[float],
        gradients: Sequence[float],
        state: AdamWState | None = None,
    ) -> tuple[list[float], AdamWState]:
        """Apply decoupled weight decay and bias-corrected Adam moments."""
        params, grad = _vector(parameters, "parameters"), _vector(gradients, "gradients")
        if len(params) != len(grad):
            raise ValueError("parameters and gradients must have equal length")
        current = state or AdamWState()
        if current.step < 0:
            raise ValueError("optimizer state step cannot be negative")
        if current.step == 0 and not current.first_moment and not current.second_moment:
            first, second = [0.0] * len(params), [0.0] * len(params)
        else:
            first = _vector(current.first_moment, "first_moment")
            second = _vector(current.second_moment, "second_moment")
            if len(first) != len(params) or len(second) != len(params):
                raise ValueError("optimizer state dimensions must match parameters")
            if any(value < 0 for value in second):
                raise ValueError("second_moment must be non-negative")

        step_number = current.step + 1
        next_first = [
            self.beta1 * m + (1 - self.beta1) * g
            for m, g in zip(first, grad)
        ]
        next_second = [
            self.beta2 * v + (1 - self.beta2) * (g * g)
            for v, g in zip(second, grad)
        ]
        correction1 = 1 - self.beta1 ** step_number
        correction2 = 1 - self.beta2 ** step_number
        updated = []
        for parameter, moment, variance in zip(params, next_first, next_second):
            m_hat = moment / correction1
            v_hat = variance / correction2
            decayed = parameter * (1 - self.learning_rate * self.weight_decay)
            updated.append(decayed - self.learning_rate * m_hat / (math.sqrt(v_hat) + self.epsilon))
        if not all(math.isfinite(value) for value in updated + next_first + next_second):
            raise ArithmeticError("AdamW produced non-finite state or parameters")
        return updated, AdamWState(step_number, next_first, next_second)
