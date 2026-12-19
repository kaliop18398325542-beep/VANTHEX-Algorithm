"""Batch-aware scaled dot-product attention reference kernel.

Inputs use [batch, sequence, feature] layout. This is a pure-Python CPU
reference implementation with explicit key/query padding masks and causal
masking. It is correctness-oriented, not a fused or accelerator kernel.
"""
from __future__ import annotations

import math
from typing import Sequence

from .tensor import Tensor


def batch_scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    key_mask: Sequence[bool] | None = None,
    query_mask: Sequence[bool] | None = None,
    causal: bool = False,
) -> Tensor:
    """Compute attention for a batch of independent sequences.

    Args:
        query: [B, Q, D]
        key: [B, K, D]
        value: [B, K, Dv]
        key_mask: optional flattened [B, K] booleans; False means padding.
        query_mask: optional flattened [B, Q] booleans; False zeros that row.
        causal: additionally disallow key positions greater than query position.

    Fully masked query rows produce exact zeros (and zero gradients), avoiding
    NaNs from softmax over an empty visible set.
    """
    if not all(isinstance(item, Tensor) and item.ndim == 3
               for item in (query, key, value)):
        raise ValueError("query, key and value must be rank-3 Tensors")
    batch, q_len, width = query.shape
    key_batch, k_len, key_width = key.shape
    value_batch, value_len, value_width = value.shape
    if batch < 1 or q_len < 1 or k_len < 1 or width < 1 or value_width < 1:
        raise ValueError("attention dimensions must be non-zero")
    if key_batch != batch or value_batch != batch or value_len != k_len:
        raise ValueError("batch and key/value sequence dimensions must match")
    if key_width != width:
        raise ValueError("query and key feature widths must match")
    if key_mask is not None and len(key_mask) != batch * k_len:
        raise ValueError("key_mask must contain B*K booleans")
    if query_mask is not None and len(query_mask) != batch * q_len:
        raise ValueError("query_mask must contain B*Q booleans")
    if key_mask is not None and any(type(flag) is not bool for flag in key_mask):
        raise ValueError("key_mask entries must be booleans")
    if query_mask is not None and any(type(flag) is not bool for flag in query_mask):
        raise ValueError("query_mask entries must be booleans")
    if not isinstance(causal, bool):
        raise ValueError("causal must be a boolean")

    scale = 1.0 / math.sqrt(width)
    probabilities: list[float] = [0.0] * (batch * q_len * k_len)
    output: list[float] = [0.0] * (batch * q_len * value_width)
    active_rows: list[bool] = [False] * (batch * q_len)

    for b in range(batch):
        for qi in range(q_len):
            row_index = b * q_len + qi
            if query_mask is not None and not query_mask[row_index]:
                continue
            visible = [
                ki for ki in range(k_len)
                if (key_mask is None or key_mask[b * k_len + ki])
                and (not causal or ki <= qi)
            ]
            if not visible:
                continue
            active_rows[row_index] = True
            qbase = row_index * width
            scores = []
            for ki in visible:
                kbase = (b * k_len + ki) * width
                scores.append(sum(query.data[qbase + d] * key.data[kbase + d]
                                  for d in range(width)) * scale)
            peak = max(scores)
            exps = [math.exp(score - peak) for score in scores]
            denominator = sum(exps)
            probs = [item / denominator for item in exps]
            for ki, prob in zip(visible, probs):
                probabilities[(b * q_len + qi) * k_len + ki] = prob
                vbase = (b * k_len + ki) * value_width
                obase = row_index * value_width
                for d in range(value_width):
                    output[obase + d] += prob * value.data[vbase + d]

    result = Tensor(tuple(output), (batch, q_len, value_width),
                    query.requires_grad or key.requires_grad or value.requires_grad)
    result._parents = (query, key, value)

    def backward() -> None:
        if result.grad is None:
            return
        grad_query = [0.0] * len(query.data)
        grad_key = [0.0] * len(key.data)
        grad_value = [0.0] * len(value.data)
        for b in range(batch):
            for qi in range(q_len):
                row_index = b * q_len + qi
                if not active_rows[row_index]:
                    continue
                obase = row_index * value_width
                qbase = row_index * width
                dprob: list[tuple[int, float]] = []
                weighted_sum = 0.0
                for ki in range(k_len):
                    prob = probabilities[row_index * k_len + ki]
                    if prob == 0.0:
                        continue
                    vbase = (b * k_len + ki) * value_width
                    grad_dot = sum(result.grad[obase + d] * value.data[vbase + d]
                                   for d in range(value_width))
                    dprob.append((ki, grad_dot))
                    weighted_sum += prob * grad_dot
                    if value.requires_grad:
                        for d in range(value_width):
                            grad_value[vbase + d] += prob * result.grad[obase + d]
                for ki, grad_probability in dprob:
                    prob = probabilities[row_index * k_len + ki]
                    grad_score = prob * (grad_probability - weighted_sum)
                    kbase = (b * k_len + ki) * width
                    if query.requires_grad:
                        for d in range(width):
                            grad_query[qbase + d] += grad_score * key.data[kbase + d] * scale
                    if key.requires_grad:
                        for d in range(width):
                            grad_key[kbase + d] += grad_score * query.data[qbase + d] * scale
        if query.requires_grad:
            query._accumulate(grad_query)
        if key.requires_grad:
            key._accumulate(grad_key)
        if value.requires_grad:
            value._accumulate(grad_value)

    result._backward = backward
    return result
