"""Small pure-Python tensor and reverse-mode autodiff engine.

Supported: scalar/1-D/2-D tensors, same-shape elementwise add/multiply,
matrix multiplication, sum, mean, ReLU and backward propagation.
This is an educational CPU reference, not a high-performance tensor backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Iterable, Sequence


def _flatten(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("tensor values must be finite")
        return (), (number,)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("tensor data must be a number or non-empty nested list/tuple")
    child_shapes = []
    flat = []
    for child in value:
        shape, values = _flatten(child)
        child_shapes.append(shape)
        flat.extend(values)
    if any(shape != child_shapes[0] for shape in child_shapes):
        raise ValueError("tensor data must be rectangular")
    return (len(value),) + child_shapes[0], tuple(flat)


def _unflatten(shape: tuple[int, ...], values: Sequence[float]):
    if not shape:
        return float(values[0])
    stride = math.prod(shape[1:]) if len(shape) > 1 else 1
    return [_unflatten(shape[1:], values[i * stride:(i + 1) * stride])
            for i in range(shape[0])]


@dataclass(eq=False)
class Tensor:
    data: tuple[float, ...]
    shape: tuple[int, ...]
    requires_grad: bool = False
    grad: tuple[float, ...] | None = field(default=None, init=False)
    _parents: tuple["Tensor", ...] = field(default=(), init=False, repr=False)
    _backward: Callable[[], None] = field(default_factory=lambda: (lambda: None), init=False, repr=False)

    def __post_init__(self):
        self.data = tuple(float(x) for x in self.data)
        if not self.shape and len(self.data) != 1:
            raise ValueError("scalar tensor must contain exactly one value")
        if (math.prod(self.shape) if self.shape else 1) != len(self.data):
            raise ValueError("data length does not match tensor shape")
        if not all(math.isfinite(x) for x in self.data):
            raise ValueError("tensor values must be finite")

    @classmethod
    def from_data(cls, value, *, requires_grad: bool = False) -> "Tensor":
        shape, flat = _flatten(value)
        return cls(flat, shape, requires_grad)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def to_list(self):
        return _unflatten(self.shape, self.data)

    def zero_grad(self) -> None:
        self.grad = None

    def _accumulate(self, values: Sequence[float]) -> None:
        if self.grad is None:
            self.grad = tuple(float(x) for x in values)
        else:
            self.grad = tuple(a + float(b) for a, b in zip(self.grad, values))

    def _result(self, data, shape, parents, backward):
        out = Tensor(tuple(data), tuple(shape), any(p.requires_grad for p in parents))
        out._parents = tuple(parents)
        out._backward = backward
        return out

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor.from_data(other)
        if self.shape != other.shape:
            raise ValueError("addition requires identical tensor shapes")
        out = self._result((a + b for a, b in zip(self.data, other.data)),
                           self.shape, (self, other), lambda: None)
        def backward():
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate(out.grad)
            if other.requires_grad:
                other._accumulate(out.grad)
        out._backward = backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor.from_data(other)
        if self.shape != other.shape:
            raise ValueError("elementwise multiplication requires identical tensor shapes")
        out = self._result((a * b for a, b in zip(self.data, other.data)),
                           self.shape, (self, other), lambda: None)
        def backward():
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate(g * b for g, b in zip(out.grad, other.data))
            if other.requires_grad:
                other._accumulate(g * a for g, a in zip(out.grad, self.data))
        out._backward = backward
        return out

    __rmul__ = __mul__

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor.from_data(other)
        if self.shape != other.shape:
            raise ValueError("subtraction requires identical tensor shapes")
        out = self._result((a - b for a, b in zip(self.data, other.data)),
                           self.shape, (self, other), lambda: None)
        def backward():
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate(out.grad)
            if other.requires_grad:
                other._accumulate(-g for g in out.grad)
        out._backward = backward
        return out

    def add_row_vector(self, bias: "Tensor") -> "Tensor":
        """Add a 1-D bias to every row of a 2-D tensor."""
        if self.ndim != 2 or bias.ndim != 1 or self.shape[1] != bias.shape[0]:
            raise ValueError("add_row_vector requires [batch, features] + [features]")
        rows, cols = self.shape
        values = tuple(self.data[i * cols + j] + bias.data[j]
                       for i in range(rows) for j in range(cols))
        out = self._result(values, self.shape, (self, bias), lambda: None)
        def backward():
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate(out.grad)
            if bias.requires_grad:
                bias._accumulate(sum(out.grad[i * cols + j] for i in range(rows))
                                 for j in range(cols))
        out._backward = backward
        return out

    def embedding_lookup(self, indices: Sequence[int]) -> "Tensor":
        """Gather rows from a 2-D embedding table with sparse-style gradient accumulation."""
        if self.ndim != 2:
            raise ValueError("embedding table must be 2-D")
        rows, width = self.shape
        ids = tuple(indices)
        if not ids or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= rows for i in ids):
            raise ValueError("embedding indices must be non-empty valid row indices")
        values = tuple(self.data[i * width + j] for i in ids for j in range(width))
        out = self._result(values, (len(ids), width), (self,), lambda: None)
        def backward():
            if out.grad is None or not self.requires_grad:
                return
            grad = [0.0] * len(self.data)
            for batch_index, row in enumerate(ids):
                for col in range(width):
                    grad[row * width + col] += out.grad[batch_index * width + col]
            self._accumulate(grad)
        out._backward = backward
        return out

    def matmul(self, other: "Tensor") -> "Tensor":
        if not isinstance(other, Tensor) or self.ndim != 2 or other.ndim != 2:
            raise ValueError("matmul currently requires two 2-D tensors")
        rows, inner = self.shape
        other_inner, cols = other.shape
        if inner != other_inner:
            raise ValueError("matmul inner dimensions do not match")
        a, b = self.data, other.data
        values = tuple(
            sum(a[i * inner + k] * b[k * cols + j] for k in range(inner))
            for i in range(rows) for j in range(cols)
        )
        out = self._result(values, (rows, cols), (self, other), lambda: None)
        def backward():
            if out.grad is None:
                return
            if self.requires_grad:
                ga = [0.0] * len(a)
                for i in range(rows):
                    for k in range(inner):
                        ga[i * inner + k] = sum(
                            out.grad[i * cols + j] * b[k * cols + j]
                            for j in range(cols)
                        )
                self._accumulate(ga)
            if other.requires_grad:
                gb = [0.0] * len(b)
                for k in range(inner):
                    for j in range(cols):
                        gb[k * cols + j] = sum(
                            a[i * inner + k] * out.grad[i * cols + j]
                            for i in range(rows)
                        )
                other._accumulate(gb)
        out._backward = backward
        return out

    def batch_matmul(self, other: "Tensor") -> "Tensor":
        """Batched matrix multiplication: [B, M, K] @ [B, K, N]."""
        if not isinstance(other, Tensor) or self.ndim != 3 or other.ndim != 3:
            raise ValueError("batch_matmul requires two 3-D tensors")
        batch, rows, inner = self.shape
        other_batch, other_inner, cols = other.shape
        if batch != other_batch or inner != other_inner:
            raise ValueError("batch_matmul dimensions do not match")
        a, b = self.data, other.data
        left_stride, right_stride = rows * inner, other_inner * cols
        values = []
        for batch_index in range(batch):
            a0, b0 = batch_index * left_stride, batch_index * right_stride
            for row in range(rows):
                for col in range(cols):
                    values.append(sum(
                        a[a0 + row * inner + k] * b[b0 + k * cols + col]
                        for k in range(inner)
                    ))
        out = self._result(values, (batch, rows, cols), (self, other), lambda: None)

        def backward():
            if out.grad is None:
                return
            if self.requires_grad:
                grad_a = [0.0] * len(a)
                for batch_index in range(batch):
                    a0 = batch_index * left_stride
                    b0 = batch_index * right_stride
                    o0 = batch_index * rows * cols
                    for row in range(rows):
                        for k in range(inner):
                            grad_a[a0 + row * inner + k] = sum(
                                out.grad[o0 + row * cols + col] *
                                b[b0 + k * cols + col] for col in range(cols)
                            )
                self._accumulate(grad_a)
            if other.requires_grad:
                grad_b = [0.0] * len(b)
                for batch_index in range(batch):
                    a0 = batch_index * left_stride
                    b0 = batch_index * right_stride
                    o0 = batch_index * rows * cols
                    for k in range(inner):
                        for col in range(cols):
                            grad_b[b0 + k * cols + col] = sum(
                                a[a0 + row * inner + k] *
                                out.grad[o0 + row * cols + col] for row in range(rows)
                            )
                other._accumulate(grad_b)

        out._backward = backward
        return out

    @staticmethod
    def concat_columns(tensors: Sequence["Tensor"]) -> "Tensor":
        """Concatenate 2-D [batch, features] tensors along the feature axis."""
        items = tuple(tensors)
        if not items or any(not isinstance(item, Tensor) or item.ndim != 2 for item in items):
            raise ValueError("concat_columns requires one or more 2-D tensors")
        rows = items[0].shape[0]
        if any(item.shape[0] != rows for item in items):
            raise ValueError("all tensors must have the same batch dimension")
        widths = tuple(item.shape[1] for item in items)
        total_width = sum(widths)
        values = []
        for row in range(rows):
            for item, width in zip(items, widths):
                start = row * width
                values.extend(item.data[start:start + width])
        out = Tensor(tuple(values), (rows, total_width),
                     any(item.requires_grad for item in items))
        out._parents = items
        def backward():
            if out.grad is None:
                return
            offset = 0
            for item, width in zip(items, widths):
                if item.requires_grad:
                    grad = []
                    for row in range(rows):
                        start = row * total_width + offset
                        grad.extend(out.grad[start:start + width])
                    item._accumulate(grad)
                offset += width
        out._backward = backward
        return out

    def scale(self, factor: float) -> "Tensor":
        factor = float(factor)
        if not math.isfinite(factor):
            raise ValueError("scale factor must be finite")
        out = self._result((x * factor for x in self.data), self.shape, (self,), lambda: None)
        def backward():
            if out.grad is not None and self.requires_grad:
                self._accumulate(g * factor for g in out.grad)
        out._backward = backward
        return out

    def transpose(self) -> "Tensor":
        if self.ndim != 2:
            raise ValueError("transpose currently requires a 2-D tensor")
        rows, cols = self.shape
        values = tuple(self.data[i * cols + j] for j in range(cols) for i in range(rows))
        out = self._result(values, (cols, rows), (self,), lambda: None)
        def backward():
            if out.grad is not None and self.requires_grad:
                self._accumulate(out.grad[j * rows + i]
                                 for i in range(rows) for j in range(cols))
        out._backward = backward
        return out

    def softmax_rows(self) -> "Tensor":
        """Numerically stable row-wise softmax for a 2-D tensor."""
        if self.ndim != 2 or self.shape[1] == 0:
            raise ValueError("softmax_rows requires a non-empty 2-D tensor")
        rows, cols = self.shape
        values = []
        for i in range(rows):
            row = self.data[i * cols:(i + 1) * cols]
            peak = max(row)
            exps = tuple(math.exp(x - peak) for x in row)
            total = sum(exps)
            values.extend(x / total for x in exps)
        out = self._result(values, self.shape, (self,), lambda: None)
        def backward():
            if out.grad is None or not self.requires_grad:
                return
            grad = [0.0] * len(self.data)
            for i in range(rows):
                start = i * cols
                y = out.data[start:start + cols]
                g = out.grad[start:start + cols]
                dot = sum(a * b for a, b in zip(y, g))
                for j in range(cols):
                    grad[start + j] = y[j] * (g[j] - dot)
            self._accumulate(grad)
        out._backward = backward
        return out

    def sum(self) -> "Tensor":
        out = self._result((sum(self.data),), (), (self,), lambda: None)
        def backward():
            if out.grad is not None and self.requires_grad:
                self._accumulate((out.grad[0],) * len(self.data))
        out._backward = backward
        return out

    def mean(self) -> "Tensor":
        out = self._result((sum(self.data) / len(self.data),), (), (self,), lambda: None)
        def backward():
            if out.grad is not None and self.requires_grad:
                self._accumulate((out.grad[0] / len(self.data),) * len(self.data))
        out._backward = backward
        return out

    def relu(self) -> "Tensor":
        out = self._result((max(0.0, x) for x in self.data),
                           self.shape, (self,), lambda: None)
        def backward():
            if out.grad is not None and self.requires_grad:
                self._accumulate(g if x > 0.0 else 0.0
                                 for g, x in zip(out.grad, self.data))
        out._backward = backward
        return out

    def backward(self, gradient: float | Sequence[float] | None = None) -> None:
        if not self.requires_grad:
            raise ValueError("cannot backpropagate from a tensor without gradients")
        if self.grad is not None:
            raise RuntimeError("backward called twice on the same graph; clear gradients first")
        if gradient is None:
            if self.shape:
                raise ValueError("non-scalar output requires an explicit gradient")
            seed = (1.0,)
        elif isinstance(gradient, (int, float)):
            seed = (float(gradient),)
        else:
            seed = tuple(float(x) for x in gradient)
        if len(seed) != len(self.data) or not all(math.isfinite(x) for x in seed):
            raise ValueError("gradient must be finite and match output size")
        topo = []
        visited = set()
        def visit(node):
            if node in visited:
                return
            visited.add(node)
            for parent in node._parents:
                visit(parent)
            topo.append(node)
        visit(self)
        self.grad = seed
        for node in reversed(topo):
            node._backward()
