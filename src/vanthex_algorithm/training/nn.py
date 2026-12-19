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


def train_step(
    loss: Tensor, parameters: Iterable[Tensor], optimizer, *,
    max_grad_norm: float | None = None,
) -> float:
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
    if max_grad_norm is not None:
        # Import locally to keep the low-level optimizer module independent of
        # neural-network layer definitions.
        from .core import clip_grad_norm
        flat_gradients, _ = clip_grad_norm(flat_gradients, max_grad_norm)
    updated = tuple(optimizer.step(flat_parameters, flat_gradients))
    if len(updated) != sum(sizes):
        raise RuntimeError("optimizer returned an invalid parameter vector")
    offset = 0
    for parameter, size in zip(params, sizes):
        parameter.data = updated[offset:offset + size]
        parameter.grad = None
        offset += size
    return loss_value


@dataclass
class LayerNorm:
    """Per-token feature LayerNorm with learnable scale and bias."""
    gamma: Tensor
    beta: Tensor
    eps: float = 1e-5

    def __post_init__(self):
        if self.gamma.ndim != 1 or self.beta.shape != self.gamma.shape:
            raise ValueError("LayerNorm gamma and beta must be matching 1-D tensors")
        if not self.gamma.requires_grad or not self.beta.requires_grad:
            raise ValueError("LayerNorm parameters must be trainable")
        if not self.eps > 0:
            raise ValueError("eps must be positive")

    @property
    def parameters(self):
        return self.gamma, self.beta

    def __call__(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.gamma.shape[0]:
            raise ValueError("LayerNorm expects [batch, features] matching gamma")
        rows, cols = inputs.shape
        means, invstds, normalized = [], [], []
        for i in range(rows):
            row = inputs.data[i * cols:(i + 1) * cols]
            mean = sum(row) / cols
            variance = sum((x - mean) ** 2 for x in row) / cols
            invstd = 1.0 / (variance + self.eps) ** 0.5
            means.append(mean)
            invstds.append(invstd)
            normalized.extend((x - mean) * invstd for x in row)
        values = tuple(normalized[j] * self.gamma.data[j] + self.beta.data[j]
                       for j in range(cols) for _ in ())  # replaced below
        values = tuple(normalized[i * cols + j] * self.gamma.data[j] + self.beta.data[j]
                       for i in range(rows) for j in range(cols))
        out = Tensor(values, inputs.shape,
                     inputs.requires_grad or self.gamma.requires_grad or self.beta.requires_grad)
        out._parents = (inputs, self.gamma, self.beta)

        def backward():
            if out.grad is None:
                return
            grad_x = [0.0] * len(inputs.data)
            grad_gamma = [0.0] * cols
            grad_beta = [0.0] * cols
            for i in range(rows):
                start = i * cols
                xhat = normalized[start:start + cols]
                dy = out.grad[start:start + cols]
                dxhat = [dy[j] * self.gamma.data[j] for j in range(cols)]
                sum_dxhat = sum(dxhat)
                sum_product = sum(dxhat[j] * xhat[j] for j in range(cols))
                for j in range(cols):
                    grad_x[start + j] = (invstds[i] / cols) * (
                        cols * dxhat[j] - sum_dxhat - xhat[j] * sum_product
                    )
                    grad_gamma[j] += dy[j] * xhat[j]
                    grad_beta[j] += dy[j]
            if inputs.requires_grad:
                inputs._accumulate(grad_x)
            if self.gamma.requires_grad:
                self.gamma._accumulate(grad_gamma)
            if self.beta.requires_grad:
                self.beta._accumulate(grad_beta)

        out._backward = backward
        return out


def _normalize_attention_mask(key_mask, sequence_length: int):
    if key_mask is None:
        return (True,) * sequence_length
    if len(key_mask) != sequence_length:
        raise ValueError("attention key_mask length must match sequence length")
    values = tuple(key_mask)
    if any(value not in (True, False, 0, 1) for value in values):
        raise ValueError("attention key_mask values must be boolean or 0/1")
    return tuple(bool(value) for value in values)


def _masked_attention_probabilities(scores: Tensor, key_mask=None, *, causal: bool = False) -> Tensor:
    """Softmax over valid keys only; all-masked rows safely produce zeros."""
    import math
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("self-attention scores must be square")
    rows, cols = scores.shape
    valid_keys = _normalize_attention_mask(key_mask, cols)
    row_validity = []
    values = []
    for row in range(rows):
        allowed = tuple(valid_keys[col] and (not causal or col <= row)
                        for col in range(cols))
        visible = tuple(scores.data[row * cols + col]
                        for col in range(cols) if allowed[col])
        if not visible:
            values.extend((0.0,) * cols)
            row_validity.append(())
            continue
        peak = max(visible)
        exps = tuple(math.exp(value - peak) for value in visible)
        total = sum(exps)
        iterator = iter(value / total for value in exps)
        values.extend(next(iterator) if allowed[col] else 0.0
                      for col in range(cols))
        row_validity.append(tuple(index for index, enabled in enumerate(allowed) if enabled))
    probabilities = Tensor(tuple(values), scores.shape, scores.requires_grad)
    probabilities._parents = (scores,)

    def backward():
        if probabilities.grad is None or not scores.requires_grad:
            return
        grad_scores = [0.0] * len(scores.data)
        for row in range(rows):
            allowed = row_validity[row]
            if not allowed:
                continue
            start = row * cols
            probs = probabilities.data[start:start + cols]
            grad = probabilities.grad[start:start + cols]
            dot = sum(probs[col] * grad[col] for col in allowed)
            for col in allowed:
                grad_scores[start + col] = probs[col] * (grad[col] - dot)
        scores._accumulate(grad_scores)

    probabilities._backward = backward
    return probabilities


@dataclass
class SelfAttention:
    """Single-head scaled dot-product self-attention for one 2-D sequence."""
    query: Linear
    key: Linear
    value: Linear
    output: Linear

    def __post_init__(self):
        widths = {self.query.weight.shape[1], self.key.weight.shape[1],
                  self.value.weight.shape[1]}
        if len(widths) != 1:
            raise ValueError("query, key and value projections must share a head width")
        head_width = self.query.weight.shape[1]
        if self.output.weight.shape[0] != head_width:
            raise ValueError("output projection input must match attention head width")

    @property
    def parameters(self):
        return (self.query.parameters + self.key.parameters +
                self.value.parameters + self.output.parameters)

    def __call__(self, inputs: Tensor, *, key_mask=None, causal: bool = False) -> Tensor:
        if inputs.ndim != 2:
            raise ValueError("SelfAttention expects [sequence_length, features]")
        q = self.query(inputs)
        k = self.key(inputs)
        v = self.value(inputs)
        scores = q.matmul(k.transpose()).scale(1.0 / (q.shape[1] ** 0.5))
        probabilities = _masked_attention_probabilities(scores, key_mask, causal=causal)
        return self.output(probabilities.matmul(v))



@dataclass
class MultiHeadSelfAttention:
    """Multi-head scaled dot-product attention over one 2-D sequence.

    Each head projects the full model width into an independent head width.
    Head outputs are concatenated and passed through a learned output
    projection. This reference implementation supports CPU 2-D tensors only.
    """
    heads: tuple[SelfAttention, ...]
    output: Linear

    def __post_init__(self):
        self.heads = tuple(self.heads)
        if not self.heads:
            raise ValueError("MultiHeadSelfAttention requires at least one head")
        input_widths = {head.query.weight.shape[0] for head in self.heads}
        head_widths = {head.query.weight.shape[1] for head in self.heads}
        if len(input_widths) != 1 or len(head_widths) != 1:
            raise ValueError("all heads must share input and head widths")
        model_width = next(iter(input_widths))
        head_width = next(iter(head_widths))
        if self.output.weight.shape != (len(self.heads) * head_width, model_width):
            raise ValueError("output projection must map concatenated heads to model width")

    @property
    def model_width(self) -> int:
        return self.heads[0].query.weight.shape[0]

    @property
    def head_width(self) -> int:
        return self.heads[0].query.weight.shape[1]

    @property
    def num_heads(self) -> int:
        return len(self.heads)

    @property
    def parameters(self):
        values = tuple(parameter for head in self.heads for parameter in head.parameters)
        return values + self.output.parameters

    def __call__(self, inputs: Tensor, *, causal: bool = False, key_mask=None) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.model_width:
            raise ValueError("MultiHeadSelfAttention expects [sequence_length, model_width]")
        outputs = tuple(
            head(inputs, key_mask=key_mask, causal=causal)
            for head in self.heads
        )
        rows = inputs.shape[0]
        width = sum(output.shape[1] for output in outputs)
        if any(output.shape[0] != rows for output in outputs):
            raise ValueError("all attention heads must preserve sequence length")
        values = tuple(
            outputs[head].data[row * outputs[head].shape[1] + col]
            for row in range(rows)
            for head in range(len(outputs))
            for col in range(outputs[head].shape[1])
        )
        concatenated = Tensor(
            values, (rows, width),
            any(output.requires_grad for output in outputs),
        )
        concatenated._parents = outputs

        def backward():
            if concatenated.grad is None:
                return
            offset = 0
            for output in outputs:
                head_width = output.shape[1]
                grad = tuple(
                    concatenated.grad[row * width + offset + col]
                    for row in range(rows) for col in range(head_width)
                )
                if output.requires_grad:
                    output._accumulate(grad)
                offset += head_width

        concatenated._backward = backward
        return self.output(concatenated)



@dataclass
class TokenEmbedding:
    """Token lookup plus learned position embeddings for a bounded sequence."""
    token_table: Embedding
    position_table: Embedding

    @property
    def parameters(self):
        return self.token_table.parameters + self.position_table.parameters

    def __call__(self, token_ids: Iterable[int]) -> Tensor:
        ids = tuple(token_ids)
        if not ids:
            raise ValueError("token_ids must not be empty")
        token_vectors = self.token_table(ids)
        positions = self.position_table(tuple(range(len(ids))))
        if token_vectors.shape != positions.shape:
            raise ValueError("token and position embedding widths must match")
        return token_vectors + positions


@dataclass
class TransformerBlock:
    """Pre-norm residual block: attention + two-layer ReLU feed-forward."""
    norm1: LayerNorm
    attention: SelfAttention | MultiHeadSelfAttention
    norm2: LayerNorm
    feedforward_in: Linear
    feedforward_out: Linear
    causal: bool = False

    def __post_init__(self):
        width = self.norm1.gamma.shape[0]
        if self.norm2.gamma.shape[0] != width:
            raise ValueError("both normalization layers must match model width")
        attention_width = (
            self.attention.model_width
            if isinstance(self.attention, MultiHeadSelfAttention)
            else self.attention.query.weight.shape[0]
        )
        if attention_width != width:
            raise ValueError("attention input width must match model width")
        if self.feedforward_in.weight.shape[0] != width:
            raise ValueError("feed-forward input width must match model width")
        if self.feedforward_out.weight.shape[1] != width:
            raise ValueError("feed-forward output width must match model width")
        if self.feedforward_in.weight.shape[1] != self.feedforward_out.weight.shape[0]:
            raise ValueError("feed-forward hidden dimensions do not match")

    @property
    def parameters(self):
        return (self.norm1.parameters + self.attention.parameters +
                self.norm2.parameters + self.feedforward_in.parameters +
                self.feedforward_out.parameters)

    def __call__(self, inputs: Tensor, *, token_mask=None) -> Tensor:
        normalized = self.norm1(inputs)
        attended_values = self.attention(
            normalized, causal=self.causal, key_mask=token_mask,
        )
        attended = inputs + attended_values
        fed = self.feedforward_out(self.feedforward_in(self.norm2(attended)).relu())
        output = attended + fed
        if token_mask is None:
            return output
        valid = _normalize_attention_mask(token_mask, output.shape[0])
        width = output.shape[1]
        masked = Tensor(
            tuple(output.data[row * width + col] if valid[row] else 0.0
                  for row in range(output.shape[0]) for col in range(width)),
            output.shape, output.requires_grad,
        )
        masked._parents = (output,)
        def backward():
            if masked.grad is not None and output.requires_grad:
                output._accumulate(
                    masked.grad[row * width + col] if valid[row] else 0.0
                    for row in range(output.shape[0]) for col in range(width)
                )
        masked._backward = backward
        return masked
