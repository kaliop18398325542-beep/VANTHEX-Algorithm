"""Unified feature-token sequence model for vision, audio, spatial and video inputs.

Inputs are upstream feature sequences, not raw media. Each present modality is
projected to a shared width, receives modality and local temporal embeddings,
then participates in shared bidirectional Transformer blocks.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping

from .factory import create_sequence_foundation, _linear
from .multimodal import FEATURE_WIDTH, MODALITIES
from .nn import Linear, TransformerBlock
from .tensor import Tensor
from .weights import ParameterRegistry


def _concat_rows(items: tuple[Tensor, ...]) -> Tensor:
    if not items or any(item.ndim != 2 for item in items):
        raise ValueError("expected one or more 2-D token sequences")
    width = items[0].shape[1]
    if any(item.shape[1] != width or item.shape[0] == 0 for item in items):
        raise ValueError("token sequences must be non-empty and share feature width")
    rows = sum(item.shape[0] for item in items)
    out = Tensor(tuple(value for item in items for value in item.data),
                 (rows, width), any(item.requires_grad for item in items))
    out._parents = items

    def backward():
        if out.grad is None:
            return
        offset = 0
        for item in items:
            size = len(item.data)
            if item.requires_grad:
                item._accumulate(out.grad[offset:offset + size])
            offset += size

    out._backward = backward
    return out


def _continuous_time_encoding(timestamps: tuple[float, ...], width: int, origin: float) -> Tensor:
    """Deterministic Fourier time features in seconds, relative to a shared origin."""
    pairs = (width + 1) // 2
    values = []
    for timestamp in timestamps:
        delta = timestamp - origin
        row = []
        for pair in range(pairs):
            fraction = pair / max(1, pairs - 1)
            period = 10.0 ** (-2.0 + 4.0 * fraction)
            phase = 2.0 * math.pi * delta / period
            row.append(math.sin(phase))
            if len(row) < width:
                row.append(math.cos(phase))
        values.extend(row[:width])
    return Tensor(tuple(values), (len(timestamps), width), False)


@dataclass
class MultimodalSequenceFoundation:
    """Shared Transformer over modality-tagged feature-token sequences.

    Each input value has shape [modality_sequence_length, feature_width].
    Missing modalities may be omitted; present modalities are concatenated in
    canonical MODALITIES order. Temporal positions restart within each modality.
    """
    adapters: dict[str, Linear]
    modality_embedding: Tensor
    position_embedding: Tensor
    blocks: tuple[TransformerBlock, ...]
    max_sequence_length: int

    def __post_init__(self):
        self.blocks = tuple(self.blocks)
        if set(self.adapters) != set(MODALITIES):
            raise ValueError("adapters must define every supported modality")
        if not self.blocks:
            raise ValueError("at least one TransformerBlock is required")
        width = self.blocks[0].norm1.gamma.shape[0]
        if self.modality_embedding.shape != (len(MODALITIES), width):
            raise ValueError("modality embedding shape does not match model width")
        if self.position_embedding.ndim != 2 or self.position_embedding.shape[1] != width:
            raise ValueError("position embedding width does not match model width")
        if self.position_embedding.shape[0] != self.max_sequence_length:
            raise ValueError("position embedding length does not match max_sequence_length")
        if any(adapter.weight.shape != (FEATURE_WIDTH, width)
               for adapter in self.adapters.values()):
            raise ValueError("all modality adapters must map feature_width to model_width")
        if any(block.norm1.gamma.shape[0] != width for block in self.blocks):
            raise ValueError("all Transformer blocks must use the same model width")
        if not self.modality_embedding.requires_grad or not self.position_embedding.requires_grad:
            raise ValueError("embedding parameters must be trainable")

    @property
    def model_width(self) -> int:
        return self.modality_embedding.shape[1]

    @property
    def parameters(self) -> tuple[Tensor, ...]:
        values = []
        for modality in MODALITIES:
            values.extend(self.adapters[modality].parameters)
        values.extend((self.modality_embedding, self.position_embedding))
        for block in self.blocks:
            values.extend(block.parameters)
        unique, seen = [], set()
        for parameter in values:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                unique.append(parameter)
        return tuple(unique)

    def parameters_for(self, inputs: Mapping[str, Tensor]) -> tuple[Tensor, ...]:
        """Return parameters participating when exactly these modalities are supplied."""
        if not isinstance(inputs, Mapping) or not inputs:
            raise ValueError("inputs must be a non-empty modality-to-Tensor mapping")
        unknown = set(inputs) - set(MODALITIES)
        if unknown:
            raise ValueError(f"unsupported modalities: {sorted(unknown)}")
        values = []
        for modality in MODALITIES:
            if modality in inputs:
                values.extend(self.adapters[modality].parameters)
        values.extend((self.modality_embedding, self.position_embedding))
        for block in self.blocks:
            values.extend(block.parameters)
        unique, seen = [], set()
        for parameter in values:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                unique.append(parameter)
        return tuple(unique)

    def __call__(
        self,
        inputs: Mapping[str, Tensor],
        *,
        validity_masks: Mapping[str, tuple[bool, ...] | list[bool]] | None = None,
        timestamps: Mapping[str, tuple[float, ...] | list[float]] | None = None,
    ) -> Tensor:
        if not isinstance(inputs, Mapping) or not inputs:
            raise ValueError("inputs must be a non-empty modality-to-Tensor mapping")
        unknown = set(inputs) - set(MODALITIES)
        if unknown:
            raise ValueError(f"unsupported modalities: {sorted(unknown)}")
        if validity_masks is not None:
            if not isinstance(validity_masks, Mapping):
                raise ValueError("validity_masks must map present modalities to boolean sequences")
            extra_masks = set(validity_masks) - set(inputs)
            if extra_masks:
                raise ValueError(f"validity masks supplied for absent modalities: {sorted(extra_masks)}")
        timestamp_values = {}
        if timestamps is not None:
            if not isinstance(timestamps, Mapping) or set(timestamps) != set(inputs):
                raise ValueError("timestamps must provide one sequence for every present modality")
            for modality, value in inputs.items():
                raw_times = tuple(timestamps[modality])
                if len(raw_times) != value.shape[0]:
                    raise ValueError(f"{modality} timestamps must match its feature sequence length")
                if any(
                    isinstance(item, bool) or not isinstance(item, (int, float))
                    or not math.isfinite(item)
                    for item in raw_times
                ):
                    raise ValueError(f"{modality} timestamps must be finite numeric seconds")
                times = tuple(float(item) for item in raw_times)
                if any(times[index] > times[index + 1] for index in range(len(times) - 1)):
                    raise ValueError(f"{modality} timestamps must be non-decreasing")
                timestamp_values[modality] = times
            time_origin = min(item for values in timestamp_values.values() for item in values)
        else:
            time_origin = 0.0
        encoded = []
        combined_mask = []
        for modality_index, modality in enumerate(MODALITIES):
            if modality not in inputs:
                continue
            value = inputs[modality]
            if (not isinstance(value, Tensor) or value.ndim != 2
                    or value.shape[1] != FEATURE_WIDTH or value.shape[0] == 0):
                raise ValueError(
                    f"{modality} input must have shape [nonzero_sequence, {FEATURE_WIDTH}]"
                )
            length = value.shape[0]
            if length > self.max_sequence_length:
                raise ValueError(
                    f"{modality} sequence length {length} exceeds limit {self.max_sequence_length}"
                )
            projected = self.adapters[modality](value)
            modality_ids = self.modality_embedding.embedding_lookup(
                (modality_index,) * length
            )
            positions = self.position_embedding.embedding_lookup(tuple(range(length)))
            modality_features = projected + modality_ids + positions
            if timestamps is not None:
                time_features = _continuous_time_encoding(
                    timestamp_values[modality], self.model_width, time_origin,
                )
                modality_features = modality_features + time_features
            encoded.append(modality_features)
            raw_mask = None if validity_masks is None else validity_masks.get(modality)
            if raw_mask is None:
                combined_mask.extend((True,) * length)
            else:
                mask = tuple(raw_mask)
                if len(mask) != length or any(value not in (True, False, 0, 1) for value in mask):
                    raise ValueError(
                        f"{modality} validity mask must contain {length} boolean or 0/1 values"
                    )
                combined_mask.extend(bool(value) for value in mask)

        hidden = _concat_rows(tuple(encoded))
        token_mask = tuple(combined_mask)
        for block in self.blocks:
            hidden = block(hidden, token_mask=token_mask)
        return hidden

    def mean_pool(self, hidden: Tensor, *, token_mask=None) -> Tensor:
        """Mean-pool valid tokens only; an all-invalid mask is rejected."""
        if hidden.ndim != 2 or hidden.shape[1] != self.model_width or hidden.shape[0] == 0:
            raise ValueError("hidden must be a non-empty [tokens, model_width] tensor")
        rows, width = hidden.shape
        raw_mask = (True,) * rows if token_mask is None else tuple(token_mask)
        if len(raw_mask) != rows:
            raise ValueError("pool token_mask length must match hidden sequence length")
        if any(value not in (True, False, 0, 1) for value in raw_mask):
            raise ValueError("pool token_mask values must be boolean or 0/1")
        valid = tuple(bool(value) for value in raw_mask)
        count = sum(valid)
        if count == 0:
            raise ValueError("cannot pool a sequence with no valid tokens")
        pooled = Tensor(
            tuple(sum(hidden.data[row * width + col] for row in range(rows) if valid[row]) / count
                  for col in range(width)),
            (1, width), hidden.requires_grad,
        )
        pooled._parents = (hidden,)

        def backward():
            if pooled.grad is not None and hidden.requires_grad:
                hidden._accumulate(
                    pooled.grad[col] / count if valid[row] else 0.0
                    for row in range(rows) for col in range(width)
                )

        pooled._backward = backward
        return pooled


def create_multimodal_sequence_foundation(
    *,
    model_width: int = 32,
    max_sequence_length: int = 128,
    num_layers: int = 2,
    feedforward_width: int = 64,
    num_heads: int = 4,
    seed: int = 0,
) -> MultimodalSequenceFoundation:
    """Create deterministic feature-token multimodal model; initialization only."""
    base = create_sequence_foundation(
        vocabulary_size=2, model_width=model_width,
        max_sequence_length=max_sequence_length, num_layers=num_layers,
        feedforward_width=feedforward_width, seed=seed,
        causal=False, num_heads=num_heads,
    )
    rng = random.Random(seed + 104729)
    adapters = {
        modality: _linear(FEATURE_WIDTH, model_width, rng)
        for modality in MODALITIES
    }
    modality_embedding = Tensor.from_data(
        [[rng.gauss(0.0, 0.02) for _ in range(model_width)]
         for _ in MODALITIES], requires_grad=True,
    )
    position_embedding = Tensor.from_data(
        [[rng.gauss(0.0, 0.02) for _ in range(model_width)]
         for _ in range(max_sequence_length)], requires_grad=True,
    )
    return MultimodalSequenceFoundation(
        adapters, modality_embedding, position_embedding,
        base.blocks, max_sequence_length,
    )


def multimodal_sequence_parameter_registry(
    model: MultimodalSequenceFoundation,
) -> ParameterRegistry:
    """Return stable parameter names for all multimodal sequence components."""
    registry = ParameterRegistry()
    registry.register("embeddings.modality", model.modality_embedding)
    registry.register("embeddings.position", model.position_embedding)
    for modality in MODALITIES:
        registry.register(f"adapters.{modality}.weight", model.adapters[modality].weight)
        if model.adapters[modality].bias is not None:
            registry.register(f"adapters.{modality}.bias", model.adapters[modality].bias)
    for layer_index, block in enumerate(model.blocks):
        prefix = f"blocks.{layer_index}"
        registry.register(prefix + ".norm1.gamma", block.norm1.gamma)
        registry.register(prefix + ".norm1.beta", block.norm1.beta)
        if hasattr(block.attention, "heads"):
            for head_index, head in enumerate(block.attention.heads):
                for name in ("query", "key", "value", "output"):
                    layer = getattr(head, name)
                    registry.register(f"{prefix}.attention.heads.{head_index}.{name}.weight", layer.weight)
                    if layer.bias is not None:
                        registry.register(f"{prefix}.attention.heads.{head_index}.{name}.bias", layer.bias)
            registry.register(prefix + ".attention.output.weight", block.attention.output.weight)
            if block.attention.output.bias is not None:
                registry.register(prefix + ".attention.output.bias", block.attention.output.bias)
        else:
            for name in ("query", "key", "value", "output"):
                layer = getattr(block.attention, name)
                registry.register(f"{prefix}.attention.{name}.weight", layer.weight)
                if layer.bias is not None:
                    registry.register(f"{prefix}.attention.{name}.bias", layer.bias)
        registry.register(prefix + ".norm2.gamma", block.norm2.gamma)
        registry.register(prefix + ".norm2.beta", block.norm2.beta)
        for name in ("feedforward_in", "feedforward_out"):
            layer = getattr(block, name)
            registry.register(f"{prefix}.{name}.weight", layer.weight)
            if layer.bias is not None:
                registry.register(f"{prefix}.{name}.bias", layer.bias)
    return registry
