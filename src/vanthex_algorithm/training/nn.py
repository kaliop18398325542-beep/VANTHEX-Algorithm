"""Minimal differentiable neural-network layers and a single-step trainer.

The implementation is intentionally small and CPU-only. Parameters are explicit
Tensor objects so initialization, checkpointing and optimizer ownership remain
under the caller's control.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .tensor import Tensor


@dataclass
class Linear:
    """Fully connected layer: y = x @ weight + bias."""
    weight: Tensor
    bias: Tensor | None = None

    def __post_init__(self) -> None:
        if self.weight.ndim != 2 or not self.weight.requires_grad:
            raise ValueError("weight must be a 2-D trainable Tensor")
        if self.bias is not None:
            if self.bias.ndim != 1 or self.bias.shape[0] != self.weight.shape[1]:
                raise ValueError("bias must match the output feature dimension")
            if not self.bias.requires_grad:
                raise ValueError("bias must be trainable")

    @property
    def parameters(self) -> tuple[Tensor, ...]:
        return (self.weight,) if self.bias is None else (self.weight, self.bias)

    def __call__(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.weight.shape[0]:
            raise ValueError("Linear expects [batch, in_features]")
        output = inputs.matmul(self.weight)
        return output if self.bias is None else output.add_row_vector(self.bias)


@dataclass
class Embedding:
    """Trainable lookup table with repeated-index gradient accumulation."""
    weight: Tensor

    def __post_init__(self) -> None:
        if self.weight.ndim != 2 or not self.weight.requires_grad:
            raise ValueError("embedding weight must be a trainable 2-D Tensor")

    @property
    def parameters(self) -> tuple[Tensor, ...]:
        return (self.weight,)

    def __call__(self, indices: Iterable[int]) -> Tensor:
        return self.weight.embedding_lookup(tuple(indices))


def train_step(loss: Tensor, parameters: Iterable[Tensor], optimizer) -> float:
    """Backpropagate a scalar loss and update explicit Tensor parameters.

    The optimizer must implement step(parameters, gradients) -> updated values.
    Gradients are cleared after a successful update. This is a reference
    single-step loop, not a batched/distributed trainer.
    """
    params = tuple(parameters)
    if not params or any(not p.requires_grad for p in params):
        raise ValueError("train_step requires trainable parameters")
    if loss.shape != ():
        raise ValueError("loss must be a scalar Tensor")
    loss_value = loss.data[0]
    loss.backward()
    if any(parameter.grad is None for parameter in params):
        raise RuntimeError("a parameter received no gradient")
    sizes = tuple(len(parameter.data) for parameter in params)
    flat_parameters = tuple(value for parameter in params for value in parameter.data)
    flat_gradients = tuple(value for parameter in params for value in parameter.grad)
    updated = tuple(optimizer.step(flat_parameters, flat_gradients))
    if len(updated) != sum(sizes):
        raise RuntimeError("optimizer returned an invalid parameter vector")
    offset = 0
    for parameter, size in zip(params, sizes):
        parameter.data = updated[offset:offset + size]
        parameter.grad = None
        offset += size
    return loss_value
