"""Deterministic constructor for train-from-scratch sequence models."""
from __future__ import annotations

import math
import random

from .nn import (Embedding, LayerNorm, Linear, MultiHeadSelfAttention, SelfAttention, TokenEmbedding, TransformerBlock)
from .sequence import SequenceFoundation
from .tensor import Tensor


def _linear(input_width: int, output_width: int, rng: random.Random) -> Linear:
    limit = math.sqrt(6.0 / (input_width + output_width))
    weight = Tensor.from_data(
        [[rng.uniform(-limit, limit) for _ in range(output_width)]
         for _ in range(input_width)],
        requires_grad=True,
    )
    bias = Tensor.from_data([0.0] * output_width, requires_grad=True)
    return Linear(weight, bias)


def _layer_norm(width: int) -> LayerNorm:
    return LayerNorm(
        Tensor.from_data([1.0] * width, requires_grad=True),
        Tensor.from_data([0.0] * width, requires_grad=True),
    )


def create_sequence_foundation(
    *,
    vocabulary_size: int = 259,
    model_width: int = 32,
    max_sequence_length: int = 128,
    num_layers: int = 2,
    feedforward_width: int = 64,
    seed: int = 0,
    causal: bool = True,
    num_heads: int = 1,
) -> SequenceFoundation:
    """Create a reproducible randomly initialized causal/bidirectional model.

    This factory initializes parameters only; it does not provide pretrained
    knowledge. Train the returned model on a real corpus before using it as an
    application language model.
    """
    for name, value in (
        ("vocabulary_size", vocabulary_size),
        ("model_width", model_width),
        ("max_sequence_length", max_sequence_length),
        ("num_layers", num_layers),
        ("feedforward_width", feedforward_width),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if vocabulary_size < 2 or model_width < 2:
        raise ValueError("vocabulary_size and model_width must be at least two")
    if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads < 1:
        raise ValueError("num_heads must be a positive integer")
    if model_width % num_heads:
        raise ValueError("model_width must be divisible by num_heads")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(causal, bool):
        raise ValueError("causal must be a boolean")

    rng = random.Random(seed)
    token_weight = Tensor.from_data(
        [[rng.gauss(0.0, 0.02) for _ in range(model_width)]
         for _ in range(vocabulary_size)],
        requires_grad=True,
    )
    position_weight = Tensor.from_data(
        [[rng.gauss(0.0, 0.02) for _ in range(model_width)]
         for _ in range(max_sequence_length)],
        requires_grad=True,
    )
    embedding = TokenEmbedding(Embedding(token_weight), Embedding(position_weight))

    blocks = []
    for _ in range(num_layers):
        if num_heads == 1:
            attention = SelfAttention(
                _linear(model_width, model_width, rng),
                _linear(model_width, model_width, rng),
                _linear(model_width, model_width, rng),
                _linear(model_width, model_width, rng),
            )
        else:
            head_width = model_width // num_heads
            heads = tuple(
                SelfAttention(
                    _linear(model_width, head_width, rng),
                    _linear(model_width, head_width, rng),
                    _linear(model_width, head_width, rng),
                    _linear(head_width, head_width, rng),
                )
                for _ in range(num_heads)
            )
            attention = MultiHeadSelfAttention(
                heads, _linear(model_width, model_width, rng)
            )
        blocks.append(
            TransformerBlock(
                _layer_norm(model_width),
                attention,
                _layer_norm(model_width),
                _linear(model_width, feedforward_width, rng),
                _linear(feedforward_width, model_width, rng),
                causal=causal,
            )
        )

    output = _linear(model_width, vocabulary_size, rng)
    return SequenceFoundation(
        embedding, tuple(blocks), output.weight, output.bias, causal=causal
    )
