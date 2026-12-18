"""A small dependency-free reverse-mode automatic differentiation engine."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Iterable


def _flatten(value: object) -> tuple[tuple[float, ...], tuple[int, ...]]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("tensor values must be finite")
        return (number,), ()
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("tensor data must be a number or a non-empty rectangular sequence")
    children = [_flatten(item) for item in value]
    child_shape = children[0][1]
    if any(shape != child_shape for _, shape in children):
        raise ValueError("tensor data must be rectangular")
    return tuple(number for values, _ in children for number in values), (len(children),) + child_shape


def _size(shape: tuple[int, ...]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def _unbroadcast(values: Sequence[float], shape: tuple[int, ...]) -> tuple[float, ...]:
    return (math.fsum(values),) if shape == () else tuple(float(value) for value in values)


class Tensor:
    """Dense row-major tensor; supports scalar broadcasting and rank-2 matmul."""

    def __init__(self, data: object, *, requires_grad: bool = False,
                 _children: Iterable[Tensor] = (), _backward: Callable[[], None] | None = None) -> None:
        self.data, self.shape = _flatten(data)
        self.requires_grad = bool(requires_grad)
        self.grad: tuple[float, ...] | None = None
        self._grad_buffer = [0.0] * len(self.data) if self.requires_grad else None
        self._prev = tuple(child for child in _children if child.requires_grad)
        self._backward = _backward or (lambda: None)

    @classmethod
    def _from_flat(cls, data: Sequence[float], shape: tuple[int, ...], *,
                   requires_grad: bool, children: Iterable[Tensor],
                   backward: Callable[[], None]) -> Tensor:
        obj = cls.__new__(cls)
        values = tuple(float(value) for value in data)
        if len(values) != _size(shape) or not all(math.isfinite(v) for v in values):
            raise ValueError("result data does not match shape or contains non-finite values")
        obj.data, obj.shape = values, shape
        obj.requires_grad = requires_grad
        obj.grad = None
        obj._grad_buffer = [0.0] * len(values) if requires_grad else None
        obj._prev = tuple(child for child in children if child.requires_grad)
        obj._backward = backward
        return obj

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return len(self.data)

    def item(self) -> float:
        if self.shape != ():
            raise ValueError("item() requires a scalar tensor")
        return self.data[0]

    def zero_grad(self) -> None:
        if self._grad_buffer is not None:
            self._grad_buffer[:] = [0.0] * len(self._grad_buffer)
        self.grad = None

    def _accumulate(self, values: Sequence[float]) -> None:
        if self._grad_buffer is not None:
            if len(values) != len(self._grad_buffer):
                raise ValueError("gradient shape mismatch")
            for index, value in enumerate(values):
                self._grad_buffer[index] += float(value)

    def _binary(self, other: object, operation: str) -> Tensor:
        rhs = other if isinstance(other, Tensor) else Tensor(other)
        if self.shape != rhs.shape and self.shape != () and rhs.shape != ():
            raise ValueError("only scalar broadcasting is supported")
        shape = rhs.shape if self.shape == () else self.shape
        count = _size(shape)
        left = self.data * count if self.shape == () else self.data
        right = rhs.data * count if rhs.shape == () else rhs.data
        if operation == "add":
            values = [a + b for a, b in zip(left, right)]
        elif operation == "sub":
            values = [a - b for a, b in zip(left, right)]
        elif operation == "mul":
            values = [a * b for a, b in zip(left, right)]
        elif operation == "div":
            if any(value == 0 for value in right):
                raise ZeroDivisionError("tensor division by zero")
            values = [a / b for a, b in zip(left, right)]
        else:
            raise ValueError("unsupported binary operation")
        result: Tensor

        def backward() -> None:
            if result._grad_buffer is None:
                return
            lg, rg = [], []
            for a, b, g in zip(left, right, result._grad_buffer):
                if operation == "add":
                    lg.append(g); rg.append(g)
                elif operation == "sub":
                    lg.append(g); rg.append(-g)
                elif operation == "mul":
                    lg.append(g * b); rg.append(g * a)
                else:
                    lg.append(g / b); rg.append(-g * a / (b * b))
            self._accumulate(_unbroadcast(lg, self.shape))
            rhs._accumulate(_unbroadcast(rg, rhs.shape))

        result = Tensor._from_flat(values, shape,
            requires_grad=self.requires_grad or rhs.requires_grad,
            children=(self, rhs), backward=backward)
        return result

    def __add__(self, other: object) -> Tensor: return self._binary(other, "add")
    def __radd__(self, other: object) -> Tensor: return self + other
    def __sub__(self, other: object) -> Tensor: return self._binary(other, "sub")
    def __rsub__(self, other: object) -> Tensor: return Tensor(other) - self
    def __mul__(self, other: object) -> Tensor: return self._binary(other, "mul")
    def __rmul__(self, other: object) -> Tensor: return self * other
    def __truediv__(self, other: object) -> Tensor: return self._binary(other, "div")
    def __rtruediv__(self, other: object) -> Tensor: return Tensor(other) / self
    def __neg__(self) -> Tensor: return self * -1.0

    def __pow__(self, exponent: float) -> Tensor:
        power = float(exponent)
        if not math.isfinite(power):
            raise ValueError("exponent must be finite")
        values = [value ** power for value in self.data]
        result: Tensor
        def backward() -> None:
            if result._grad_buffer is not None:
                if power == 0:
                    self._accumulate([0.0] * self.numel)
                else:
                    self._accumulate([g * power * (v ** (power - 1))
                                      for v, g in zip(self.data, result._grad_buffer)])
        result = Tensor._from_flat(values, self.shape, requires_grad=self.requires_grad,
                                   children=(self,), backward=backward)
        return result

    def sum(self) -> Tensor:
        result: Tensor
        def backward() -> None:
            if result._grad_buffer is not None:
                self._accumulate([result._grad_buffer[0]] * self.numel)
        result = Tensor._from_flat((math.fsum(self.data),), (), requires_grad=self.requires_grad,
                                   children=(self,), backward=backward)
        return result

    def mean(self) -> Tensor:
        return self.sum() / self.numel

    def relu(self) -> Tensor:
        values = [max(0.0, value) for value in self.data]
        result: Tensor
        def backward() -> None:
            if result._grad_buffer is not None:
                self._accumulate([g if v > 0 else 0.0
                                  for v, g in zip(self.data, result._grad_buffer)])
        result = Tensor._from_flat(values, self.shape, requires_grad=self.requires_grad,
                                   children=(self,), backward=backward)
        return result

    def exp(self) -> Tensor:
        values = [math.exp(value) for value in self.data]
        result: Tensor
        def backward() -> None:
            if result._grad_buffer is not None:
                self._accumulate([g * v for g, v in zip(result._grad_buffer, result.data)])
        result = Tensor._from_flat(values, self.shape, requires_grad=self.requires_grad,
                                   children=(self,), backward=backward)
        return result

    def log(self) -> Tensor:
        if any(value <= 0 for value in self.data):
            raise ValueError("log() requires strictly positive values")
        values = [math.log(value) for value in self.data]
        result: Tensor
        def backward() -> None:
            if result._grad_buffer is not None:
                self._accumulate([g / v for g, v in zip(result._grad_buffer, self.data)])
        result = Tensor._from_flat(values, self.shape, requires_grad=self.requires_grad,
                                   children=(self,), backward=backward)
        return result

    def matmul(self, other: Tensor) -> Tensor:
        if not isinstance(other, Tensor) or self.ndim != 2 or other.ndim != 2:
            raise ValueError("matmul() currently supports rank-2 tensors only")
        rows, inner = self.shape
        other_inner, columns = other.shape
        if inner != other_inner:
            raise ValueError("matmul() inner dimensions do not match")
        output = [math.fsum(self.data[r * inner + k] * other.data[k * columns + c]
                            for k in range(inner))
                  for r in range(rows) for c in range(columns)]
        result: Tensor
        def backward() -> None:
            if result._grad_buffer is None:
                return
            left_grad, right_grad = [0.0] * self.numel, [0.0] * other.numel
            for r in range(rows):
                for c in range(columns):
                    g = result._grad_buffer[r * columns + c]
                    for k in range(inner):
                        left_grad[r * inner + k] += g * other.data[k * columns + c]
                        right_grad[k * columns + c] += self.data[r * inner + k] * g
            self._accumulate(left_grad)
            other._accumulate(right_grad)
        result = Tensor._from_flat(output, (rows, columns),
            requires_grad=self.requires_grad or other.requires_grad,
            children=(self, other), backward=backward)
        return result

    def backward(self, gradient: object | None = None) -> None:
        if not self.requires_grad:
            raise ValueError("cannot backpropagate from a tensor that does not require gradients")
        if gradient is None:
            if self.shape != ():
                raise ValueError("non-scalar outputs require an explicit gradient")
            seed = (1.0,)
        else:
            seed, seed_shape = _flatten(gradient)
            if seed_shape != self.shape:
                raise ValueError("backward gradient shape must match output shape")
        topo: list[Tensor] = []
        visited: set[int] = set()
        def visit(node: Tensor) -> None:
            if id(node) in visited: return
            visited.add(id(node))
            for parent in node._prev: visit(parent)
            topo.append(node)
        visit(self)
        # Intermediate gradients are per-pass; leaf gradients accumulate until zero_grad().
        for node in topo:
            if node._prev and node._grad_buffer is not None:
                node._grad_buffer[:] = [0.0] * len(node._grad_buffer)
        self._accumulate(seed)
        for node in reversed(topo): node._backward()
        for node in topo:
            if node._grad_buffer is not None:
                node.grad = tuple(node._grad_buffer)

    def __repr__(self) -> str:
        return f"Tensor(data={self.data!r}, shape={self.shape!r}, requires_grad={self.requires_grad})"


def numerical_gradient(function: Callable[[Sequence[float]], float],
                       values: Sequence[float], *, epsilon: float = 1e-6) -> tuple[float, ...]:
    """Central finite-difference gradient for checking small scalar functions."""
    points, step = [float(v) for v in values], float(epsilon)
    if not points or not all(math.isfinite(v) for v in points):
        raise ValueError("values must be a non-empty finite sequence")
    if not math.isfinite(step) or step <= 0:
        raise ValueError("epsilon must be finite and positive")
    gradients = []
    for index in range(len(points)):
        plus, minus = points.copy(), points.copy()
        plus[index] += step; minus[index] -= step
        high, low = float(function(plus)), float(function(minus))
        if not math.isfinite(high) or not math.isfinite(low):
            raise ValueError("function must return finite values")
        gradients.append((high - low) / (2 * step))
    return tuple(gradients)
