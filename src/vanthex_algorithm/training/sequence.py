"""Trainable sequence foundation built on VANTHEX's CPU autodiff primitives.

This is a small bidirectional masked-token encoder reference, not a causal
text generator or pretrained language model. Training samples are pairs of
(token_ids, target_ids) with equal non-zero lengths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .nn import MultiHeadSelfAttention, TokenEmbedding, TransformerBlock, train_step
from .cache import (
    BatchPagedSequenceKVCacheView, PagedSequenceKVCache, SequenceKVCache,
)
from .tensor import Tensor
from .batch import DecodeBatch
from .batch_attention import batch_scaled_dot_product_attention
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

    def forward_cached(
        self, token_id: int,
        cache: SequenceKVCache | PagedSequenceKVCache | BatchPagedSequenceKVCacheView,
    ) -> Tensor:
        """Run one causal token using per-layer key/value caches.

        Cache positions use the learned absolute position table. When a context
        window must slide, callers should reset the cache and replay the retained
        tokens so their positions are re-indexed exactly like __call__.
        """
        if not self.causal:
            raise ValueError("cached decoding requires model.causal=True")
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise ValueError("token_id must be an integer")
        if token_id < 0 or token_id >= self.vocabulary_size:
            raise ValueError("token_id is outside the vocabulary")
        if not isinstance(cache, (
            SequenceKVCache, PagedSequenceKVCache, BatchPagedSequenceKVCacheView,
        )):
            raise TypeError(
                "cache must be a SequenceKVCache, PagedSequenceKVCache, "
                "or BatchPagedSequenceKVCacheView"
            )
        if cache.model_identity is None:
            cache.bind(self)
        elif cache.model_identity != id(self):
            raise ValueError("KV cache belongs to a different model instance")

        position = len(cache.token_ids)
        max_context = self.embedding.position_table.weight.shape[0]
        if position >= max_context:
            raise ValueError("KV cache is full; reset and replay the retained context")

        hidden = self.embedding.token_table((token_id,)) + self.embedding.position_table((position,))
        for layer_index, block in enumerate(self.blocks):
            normalized = block.norm1(hidden)
            if isinstance(block.attention, MultiHeadSelfAttention):
                head_layers = block.attention.heads
            else:
                head_layers = (block.attention,)

            head_outputs = []
            for head_index, head in enumerate(head_layers):
                query = head.query(normalized)
                key = head.key(normalized)
                value = head.value(normalized)
                cache.append(layer_index, head_index, key.data, value.data)
                cached_keys = Tensor.from_data(cache.keys[layer_index][head_index])
                cached_values = Tensor.from_data(cache.values[layer_index][head_index])
                scores = query.matmul(cached_keys.transpose()).scale(
                    1.0 / (query.shape[1] ** 0.5)
                )
                attended = scores.softmax_rows().matmul(cached_values)
                head_outputs.append(head.output(attended))

            if isinstance(block.attention, MultiHeadSelfAttention):
                combined = Tensor.concat_columns(head_outputs)
                attended_values = block.attention.output(combined)
            else:
                attended_values = head_outputs[0]
            hidden = hidden + attended_values
            fed = block.feedforward_out(
                block.feedforward_in(block.norm2(hidden)).relu()
            )
            hidden = hidden + fed

        cache.token_ids.append(token_id)
        return hidden.matmul(self.output_weight).add_row_vector(self.output_bias)



    def forward_decode_batch(
        self,
        batch: DecodeBatch,
        caches: Mapping[str, SequenceKVCache | PagedSequenceKVCache | BatchPagedSequenceKVCacheView],
    ) -> Tensor:
        """Execute one decode step for a ragged set of cached requests.

        Linear projections and feed-forward layers run over the full request
        batch. Attention uses a padded [B, 1, K, D] reference path with an
        explicit per-request key mask. This is a real CPU batch execution path,
        but remains a pure-Python correctness kernel rather than an optimized
        GPU/fused implementation.
        """
        if not self.causal:
            raise ValueError("batched cached decoding requires model.causal=True")
        if not isinstance(batch, DecodeBatch):
            raise TypeError("batch must be a DecodeBatch")
        if not isinstance(caches, Mapping):
            raise TypeError("caches must map request IDs to KV cache objects")
        if len(caches) != batch.batch_size or set(caches) != set(batch.request_ids):
            raise ValueError("caches must contain exactly one entry per batch request")

        max_context = self.embedding.position_table.weight.shape[0]
        for request_id, token_id, position_id in zip(
            batch.request_ids, batch.token_ids, batch.position_ids
        ):
            if token_id >= self.vocabulary_size:
                raise ValueError("token_id is outside the vocabulary")
            if position_id >= max_context:
                raise ValueError("position_id exceeds model context capacity")
            cache = caches[request_id]
            if not isinstance(cache, (
                SequenceKVCache, PagedSequenceKVCache, BatchPagedSequenceKVCacheView,
            )):
                raise TypeError("each cache must implement a supported sequence KV cache")
            if cache.model_identity is None:
                cache.bind(self)
            elif cache.model_identity != id(self):
                raise ValueError("KV cache belongs to a different model instance")
            if len(cache.token_ids) != position_id:
                raise ValueError(
                    f"request {request_id!r} position does not match its cached history"
                )

            # Validate every cache stream before mutating any request. A corrupt
            # or partially populated cache must fail before this batch appends
            # the new token to otherwise healthy requests.
            if len(cache.keys) != len(self.blocks) or len(cache.values) != len(self.blocks):
                raise ValueError(f"request {request_id!r} cache layer count is invalid")
            for layer_index, block in enumerate(self.blocks):
                heads = (
                    block.attention.heads
                    if isinstance(block.attention, MultiHeadSelfAttention)
                    else (block.attention,)
                )
                if (len(cache.keys[layer_index]) != len(heads)
                        or len(cache.values[layer_index]) != len(heads)):
                    raise ValueError(
                        f"request {request_id!r} cache head count is invalid"
                    )
                for head_index, head in enumerate(heads):
                    key_rows = cache.keys[layer_index][head_index]
                    value_rows = cache.values[layer_index][head_index]
                    if len(key_rows) != position_id or len(value_rows) != position_id:
                        raise ValueError(
                            f"request {request_id!r} cache stream length is inconsistent"
                        )
                    key_width = head.key.weight.shape[1]
                    value_width = head.value.weight.shape[1]
                    if (any(len(row) != key_width for row in key_rows)
                            or any(len(row) != value_width for row in value_rows)):
                        raise ValueError(
                            f"request {request_id!r} cache row width is invalid"
                        )

        width = self.embedding.token_table.weight.shape[1]
        embedded_rows = []
        for token_id, position_id in zip(batch.token_ids, batch.position_ids):
            token = self.embedding.token_table((token_id,))
            position = self.embedding.position_table((position_id,))
            embedded_rows.extend((a + b) for a, b in zip(token.data, position.data))
        hidden = Tensor(tuple(embedded_rows), (batch.batch_size, width))

        for layer_index, block in enumerate(self.blocks):
            normalized = block.norm1(hidden)
            heads = (
                block.attention.heads
                if isinstance(block.attention, MultiHeadSelfAttention)
                else (block.attention,)
            )
            head_outputs = []
            for head_index, head in enumerate(heads):
                queries = head.query(normalized)
                keys = head.key(normalized)
                values = head.value(normalized)
                for row, request_id in enumerate(batch.request_ids):
                    start = row * queries.shape[1]
                    caches[request_id].append(
                        layer_index, head_index,
                        tuple(keys.data[start:start + keys.shape[1]]),
                        tuple(values.data[start:start + values.shape[1]]),
                    )

                key_rows_by_request = [
                    caches[request_id].keys[layer_index][head_index]
                    for request_id in batch.request_ids
                ]
                value_rows_by_request = [
                    caches[request_id].values[layer_index][head_index]
                    for request_id in batch.request_ids
                ]
                key_lengths = tuple(len(rows) for rows in key_rows_by_request)
                if any(length == 0 for length in key_lengths):
                    raise RuntimeError("attention cache unexpectedly contains no keys")
                max_keys = max(key_lengths)
                key_width = queries.shape[1]
                value_width = values.shape[1]
                padded_keys, padded_values, key_mask = [], [], []
                for key_rows, value_rows in zip(
                    key_rows_by_request, value_rows_by_request
                ):
                    if len(key_rows) != len(value_rows):
                        raise RuntimeError("cached key/value lengths do not match")
                    if any(len(row) != key_width for row in key_rows):
                        raise RuntimeError("cached key width does not match query width")
                    if any(len(row) != value_width for row in value_rows):
                        raise RuntimeError("cached value width does not match value width")
                    for index in range(max_keys):
                        if index < len(key_rows):
                            padded_keys.extend(key_rows[index])
                            padded_values.extend(value_rows[index])
                            key_mask.append(True)
                        else:
                            padded_keys.extend((0.0,) * key_width)
                            padded_values.extend((0.0,) * value_width)
                            key_mask.append(False)

                query_batch = Tensor(
                    tuple(queries.data),
                    (batch.batch_size, 1, key_width),
                    queries.requires_grad,
                )
                key_batch = Tensor(
                    tuple(padded_keys), (batch.batch_size, max_keys, key_width)
                )
                value_batch = Tensor(
                    tuple(padded_values), (batch.batch_size, max_keys, value_width)
                )
                attended = batch_scaled_dot_product_attention(
                    query_batch, key_batch, value_batch,
                    key_mask=tuple(key_mask),
                )
                attended_rows = Tensor(
                    tuple(attended.data), (batch.batch_size, value_width),
                    attended.requires_grad,
                )
                head_outputs.append(head.output(attended_rows))

            if isinstance(block.attention, MultiHeadSelfAttention):
                combined = Tensor.concat_columns(head_outputs)
                attended_values = block.attention.output(combined)
            else:
                attended_values = head_outputs[0]
            hidden = hidden + attended_values
            fed = block.feedforward_out(
                block.feedforward_in(block.norm2(hidden)).relu()
            )
            hidden = hidden + fed

        for request_id, token_id in zip(batch.request_ids, batch.token_ids):
            caches[request_id].token_ids.append(token_id)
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
    *,
    max_grad_norm: float | None = None,
) -> dict[str, float | int]:
    """Run one online epoch with optional LR scheduling and global norm clipping."""
    total_loss = 0.0
    count = 0
    for input_ids, target_ids in samples:
        inputs, targets = _normalize_sample(input_ids, target_ids)
        loss = token_cross_entropy(model(inputs), targets)
        if scheduler is not None:
            if not hasattr(optimizer, "learning_rate") or not hasattr(scheduler, "step"):
                raise TypeError("scheduler requires an optimizer with learning_rate and a step() method")
            optimizer.learning_rate = scheduler.step()
        total_loss += train_step(
            loss, model.parameters, optimizer, max_grad_norm=max_grad_norm
        )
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
