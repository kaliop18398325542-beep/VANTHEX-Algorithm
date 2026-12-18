"""Trainable sequence foundation built on VANTHEX's CPU autodiff primitives.

This is a small bidirectional masked-token encoder reference, not a causal
text generator or pretrained language model. Training samples are pairs of
(token_ids, target_ids) with equal non-zero lengths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .nn import MultiHeadSelfAttention, TokenEmbedding, TransformerBlock, train_step
from .tensor import Tensor
from .weights import ParameterRegistry


def token_cross_entropy(logits: Tensor, targets: Sequence[int]) -> Tensor:
    """Mean stable cross-entropy over positions, with exact logits gradients."""
    ids = tuple(targets)
    if logits.ndim != 2 or len(ids) != logits.shape[0]:
        raise ValueError("targets length must match logits sequence dimension")
    rows, vocab = logits.shape
    if vocab < 2 or any(not isinstance(value, int) or isinstance(value, bool)
                        or value < 0 or value >= vocab for value in ids):
        raise ValueError("target token ids must be valid vocabulary indices")
    losses = []
    gradients = []
    for row in range(rows):
        start = row * vocab
        values = logits.data[start:start + vocab]
        peak = max(values)
        exps = tuple(math.exp(value - peak) for value in values)
        total = sum(exps)
        probabilities = tuple(value / total for value in exps)
        losses.append(-(values[ids[row]] - peak - math.log(total)))
        gradients.extend((probabilities[j] - (1.0 if j == ids[row] else 0.0)) / rows
                         for j in range(vocab))
    loss = Tensor((sum(losses) / rows,), (), logits.requires_grad)
    loss._parents = (logits,)

    def backward():
        if loss.grad is not None and logits.requires_grad:
            scale = loss.grad[0]
            logits._accumulate(value * scale for value in gradients)

    loss._backward = backward
    return loss


@dataclass
class SequenceFoundation:
    """Token + position embeddings, stacked TransformerBlocks and vocab head.

    Set causal=True to apply a causal mask in every block for next-token
    training/generation. The default remains bidirectional for compatibility.
    This is a CPU reference model, not a pretrained language model.
    """
    embedding: TokenEmbedding
    blocks: tuple[TransformerBlock, ...]
    output_weight: Tensor
    output_bias: Tensor
    causal: bool = False

    def __post_init__(self):
        self.blocks = tuple(self.blocks)
        for block in self.blocks:
            block.causal = self.causal
        width = self.embedding.token_table.weight.shape[1]
        if self.embedding.position_table.weight.shape[1] != width:
            raise ValueError("token and position embedding widths must match")
        if not self.blocks:
            raise ValueError("at least one TransformerBlock is required")
        if self.output_weight.ndim != 2 or self.output_weight.shape[0] != width:
            raise ValueError("output weight must have shape [model_width, vocabulary]")
        if self.output_bias.shape != (self.output_weight.shape[1],):
            raise ValueError("output bias must match vocabulary size")
        if not self.output_weight.requires_grad or not self.output_bias.requires_grad:
            raise ValueError("output parameters must be trainable")
        if any(block.norm1.gamma.shape[0] != width for block in self.blocks):
            raise ValueError("all Transformer blocks must match embedding width")

    @property
    def vocabulary_size(self) -> int:
        return self.output_weight.shape[1]

    @property
    def parameters(self) -> tuple[Tensor, ...]:
        values = list(self.embedding.parameters)
        for block in self.blocks:
            values.extend(block.parameters)
        values.extend((self.output_weight, self.output_bias))
        unique = []
        seen = set()
        for parameter in values:
            identity = id(parameter)
            if identity not in seen:
                seen.add(identity)
                unique.append(parameter)
        return tuple(unique)

    def __call__(self, token_ids: Iterable[int]) -> Tensor:
        hidden = self.embedding(tuple(token_ids))
        for block in self.blocks:
            hidden = block(hidden)
        return hidden.matmul(self.output_weight).add_row_vector(self.output_bias)


def sequence_parameter_registry(model: SequenceFoundation) -> ParameterRegistry:
    """Create a stable named registry for every unique sequence-model parameter."""
    registry = ParameterRegistry()
    seen: set[int] = set()

    def add(name: str, parameter: Tensor) -> None:
        identity = id(parameter)
        if identity not in seen:
            registry.register(name, parameter)
            seen.add(identity)

    add("embedding.token.weight", model.embedding.token_table.weight)
    add("embedding.position.weight", model.embedding.position_table.weight)

    def add_linear(prefix: str, layer) -> None:
        add(prefix + ".weight", layer.weight)
        if layer.bias is not None:
            add(prefix + ".bias", layer.bias)

    for index, block in enumerate(model.blocks):
        prefix = f"blocks.{index}"
        add(prefix + ".norm1.gamma", block.norm1.gamma)
        add(prefix + ".norm1.beta", block.norm1.beta)
        if isinstance(block.attention, MultiHeadSelfAttention):
            for head_index, head in enumerate(block.attention.heads):
                for name in ("query", "key", "value", "output"):
                    add_linear(
                        f"{prefix}.attention.heads.{head_index}.{name}",
                        getattr(head, name),
                    )
            add_linear(prefix + ".attention.output", block.attention.output)
        else:
            for name in ("query", "key", "value", "output"):
                add_linear(prefix + ".attention." + name, getattr(block.attention, name))
        add(prefix + ".norm2.gamma", block.norm2.gamma)
        add(prefix + ".norm2.beta", block.norm2.beta)
        add_linear(prefix + ".feedforward_in", block.feedforward_in)
        add_linear(prefix + ".feedforward_out", block.feedforward_out)

    add("output.weight", model.output_weight)
    add("output.bias", model.output_bias)
    return registry


def _normalize_sample(input_ids, target_ids):
    inputs, targets = tuple(input_ids), tuple(target_ids)
    if not inputs or len(inputs) != len(targets):
        raise ValueError("each sample needs equal, non-empty input and target sequences")
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
           for value in inputs):
        raise ValueError("input token ids must be non-negative integers")
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
           for value in targets):
        raise ValueError("target token ids must be non-negative integers")
    return inputs, targets


def train_epoch(
    model: SequenceFoundation,
    samples: Iterable[tuple[Sequence[int], Sequence[int]]],
    optimizer,
    scheduler=None,
) -> dict[str, float | int]:
    """Run one online epoch, optionally scheduling LR before each update."""
    total_loss = 0.0
    count = 0
    for input_ids, target_ids in samples:
        inputs, targets = _normalize_sample(input_ids, target_ids)
        loss = token_cross_entropy(model(inputs), targets)
        if scheduler is not None:
            if not hasattr(optimizer, "learning_rate") or not hasattr(scheduler, "step"):
                raise TypeError("scheduler requires an optimizer with learning_rate and a step() method")
            optimizer.learning_rate = scheduler.step()
        total_loss += train_step(loss, model.parameters, optimizer)
        count += 1
    if count == 0:
        raise ValueError("training epoch requires at least one sample")
    return {"loss": total_loss / count, "samples": count}


def evaluate(
    model: SequenceFoundation,
    samples: Iterable[tuple[Sequence[int], Sequence[int]]],
) -> dict[str, float | int]:
    """Evaluate mean token cross-entropy without updating model parameters."""
    total_loss = 0.0
    count = 0
    for input_ids, target_ids in samples:
        inputs, targets = _normalize_sample(input_ids, target_ids)
        total_loss += token_cross_entropy(model(inputs), targets).data[0]
        count += 1
    if count == 0:
        raise ValueError("evaluation requires at least one sample")
    return {"loss": total_loss / count, "samples": count}
