"""Causal attention primitives for autoregressive sequence models.

This module keeps the existing bidirectional SelfAttention behavior intact and
adds an explicitly causal variant. It is a small CPU reference implementation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .nn import SelfAttention
from .tensor import Tensor


@dataclass
class CausalSelfAttention(SelfAttention):
    """Single-head self-attention that prevents position i seeing positions > i."""

    def __call__(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2:
            raise ValueError("CausalSelfAttention expects [sequence_length, features]")
        q = self.query(inputs)
        k = self.key(inputs)
        v = self.value(inputs)
        scores = q.matmul(k.transpose()).scale(1.0 / math.sqrt(q.shape[1]))
        rows, cols = scores.shape
        if rows != cols:
            raise ValueError("causal self-attention requires a square score matrix")

        probabilities = []
        for row in range(rows):
            start = row * cols
            visible = scores.data[start:start + row + 1]
            peak = max(visible)
            exps = tuple(math.exp(value - peak) for value in visible)
            total = sum(exps)
            probabilities.extend(value / total for value in exps)
            probabilities.extend(0.0 for _ in range(cols - row - 1))

        weights = Tensor(tuple(probabilities), scores.shape, scores.requires_grad)
        weights._parents = (scores,)

        def backward():
            if weights.grad is None or not scores.requires_grad:
                return
            grad_scores = [0.0] * len(scores.data)
            for row in range(rows):
                start = row * cols
                probs = weights.data[start:start + row + 1]
                grad = weights.grad[start:start + row + 1]
                dot = sum(p * g for p, g in zip(probs, grad))
                for col, (prob, grad_value) in enumerate(zip(probs, grad)):
                    grad_scores[start + col] = prob * (grad_value - dot)
            scores._accumulate(grad_scores)

        weights._backward = backward
        return self.output(weights.matmul(v))
