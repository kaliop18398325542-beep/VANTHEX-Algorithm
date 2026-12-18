"""Deterministic initializers and named trainable-parameter management."""
from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping

from .tensor import Tensor


def _shape(shape: Iterable[int]) -> tuple[int, ...]:
    result = tuple(shape)
    if not result or any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in result):
        raise ValueError("shape must contain positive integers")
    return result


def _tensor(shape: tuple[int, ...], values, *, requires_grad: bool) -> Tensor:
    return Tensor(tuple(values), shape, requires_grad)


def zeros(shape: Iterable[int], *, requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    return _tensor(dims, (0.0 for _ in range(math.prod(dims))), requires_grad=requires_grad)


def ones(shape: Iterable[int], *, requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    return _tensor(dims, (1.0 for _ in range(math.prod(dims))), requires_grad=requires_grad)


def normal(shape: Iterable[int], *, mean: float = 0.0, std: float = 1.0,
           seed: int | None = None, requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
        raise ValueError("mean must be finite and std must be finite and non-negative")
    rng = random.Random(seed)
    values = (rng.gauss(mean, std) for _ in range(math.prod(dims)))
    return _tensor(dims, values, requires_grad=requires_grad)


def uniform(shape: Iterable[int], *, low: float = -1.0, high: float = 1.0,
            seed: int | None = None, requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError("uniform bounds must be finite and low < high")
    rng = random.Random(seed)
    return _tensor(dims, (rng.uniform(low, high) for _ in range(math.prod(dims))),
                   requires_grad=requires_grad)


def xavier_uniform(shape: Iterable[int], *, gain: float = 1.0,
                   seed: int | None = None, requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    if len(dims) != 2 or not math.isfinite(gain) or gain <= 0:
        raise ValueError("Xavier initialization requires a 2-D shape and positive finite gain")
    fan_in, fan_out = dims
    limit = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return uniform(dims, low=-limit, high=limit, seed=seed, requires_grad=requires_grad)


def xavier_normal(shape: Iterable[int], *, gain: float = 1.0,
                  seed: int | None = None, requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    if len(dims) != 2 or not math.isfinite(gain) or gain <= 0:
        raise ValueError("Xavier initialization requires a 2-D shape and positive finite gain")
    fan_in, fan_out = dims
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    return normal(dims, std=std, seed=seed, requires_grad=requires_grad)


def he_uniform(shape: Iterable[int], *, seed: int | None = None,
               requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    if len(dims) != 2:
        raise ValueError("He initialization currently requires a 2-D shape")
    limit = math.sqrt(6.0 / dims[0])
    return uniform(dims, low=-limit, high=limit, seed=seed, requires_grad=requires_grad)


def he_normal(shape: Iterable[int], *, seed: int | None = None,
              requires_grad: bool = True) -> Tensor:
    dims = _shape(shape)
    if len(dims) != 2:
        raise ValueError("He initialization currently requires a 2-D shape")
    return normal(dims, std=math.sqrt(2.0 / dims[0]), seed=seed,
                  requires_grad=requires_grad)


class ParameterRegistry:
    """Stable named parameter set with explicit freezing and strict state loading."""

    def __init__(self) -> None:
        self._parameters: dict[str, Tensor] = {}

    def register(self, name: str, parameter: Tensor) -> Tensor:
        if not isinstance(name, str) or not name.strip() or "." in name.strip():
            raise ValueError("parameter name must be a non-empty simple name")
        if name in self._parameters:
            raise ValueError(f"duplicate parameter name: {name}")
        if not isinstance(parameter, Tensor):
            raise TypeError("parameter must be a Tensor")
        self._parameters[name] = parameter
        return parameter

    def freeze(self, name: str) -> None:
        self._parameters[name].requires_grad = False

    def unfreeze(self, name: str) -> None:
        self._parameters[name].requires_grad = True

    def named_parameters(self, *, trainable_only: bool = False):
        return tuple((name, value) for name, value in self._parameters.items()
                     if not trainable_only or value.requires_grad)

    def parameters(self, *, trainable_only: bool = False) -> tuple[Tensor, ...]:
        return tuple(value for _, value in self.named_parameters(trainable_only=trainable_only))

    def state_dict(self) -> dict[str, dict[str, object]]:
        return {
            name: {"shape": list(parameter.shape), "data": list(parameter.data)}
            for name, parameter in self._parameters.items()
        }

    def load_state_dict(self, state: Mapping[str, Mapping[str, object]], *,
                        strict: bool = True) -> None:
        if strict and set(state) != set(self._parameters):
            missing = sorted(set(self._parameters) - set(state))
            unexpected = sorted(set(state) - set(self._parameters))
            raise ValueError(f"parameter keys mismatch; missing={missing}, unexpected={unexpected}")
        staged: dict[str, tuple[float, ...]] = {}
        for name, item in state.items():
            if name not in self._parameters:
                if strict:
                    raise ValueError(f"unexpected parameter: {name}")
                continue
            try:
                shape = tuple(item["shape"])
                data = tuple(float(x) for x in item["data"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid state for parameter {name}") from exc
            parameter = self._parameters[name]
            if shape != parameter.shape or len(data) != len(parameter.data):
                raise ValueError(f"shape mismatch for parameter {name}")
            if not all(math.isfinite(x) for x in data):
                raise ValueError(f"non-finite value in parameter {name}")
            staged[name] = data
        for name, data in staged.items():
            self._parameters[name].data = data
            self._parameters[name].zero_grad()
