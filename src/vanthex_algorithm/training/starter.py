"""Load the committed deterministic VANTHEX starter parameter set.

The starter is a small 16 -> 32 ReLU -> 8 reference MLP. Its committed
parameters are seeded initial values, not trained or pretrained weights.
"""
from __future__ import annotations

from pathlib import Path

from .checkpoint import load_weights
from .nn import Linear
from .tensor import Tensor
from .weights import ParameterRegistry


def load_starter_model(checkpoint_path=None):
    """Return (encoder, head, registry, metadata) loaded from starter weights."""
    path = Path(checkpoint_path) if checkpoint_path is not None else (
        Path(__file__).resolve().parents[3] / "weights" / "vanthex_starter_v1.json"
    )
    registry = ParameterRegistry()
    encoder_weight = registry.register(
        "encoder.weight", Tensor.from_data([[0.0] * 32 for _ in range(16)], requires_grad=True)
    )
    encoder_bias = registry.register(
        "encoder.bias", Tensor.from_data([0.0] * 32, requires_grad=True)
    )
    head_weight = registry.register(
        "head.weight", Tensor.from_data([[0.0] * 8 for _ in range(32)], requires_grad=True)
    )
    head_bias = registry.register(
        "head.bias", Tensor.from_data([0.0] * 8, requires_grad=True)
    )
    metadata = load_weights(path, registry, strict=True)
    return Linear(encoder_weight, encoder_bias), Linear(head_weight, head_bias), registry, metadata


def relu_model(encoder: Linear, head: Linear, inputs: Tensor) -> Tensor:
    """Forward pass for the starter MLP: Linear -> ReLU -> Linear."""
    return head(encoder(inputs).relu())
