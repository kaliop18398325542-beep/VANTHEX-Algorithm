"""Declarative parameter layout and non-allocating checkpoint validation.

The layout mirrors sequence_parameter_registry() and create_sequence_foundation()
without constructing Tensor objects or allocating model weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .model_profile import SequenceModelDimensions, sequence_parameter_count
from .safetensors_io import SafeTensorFile, verify_safetensors_sharded_f16


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    shape: tuple[int, ...]

    @property
    def numel(self) -> int:
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result

    @property
    def fp16_bytes(self) -> int:
        return self.numel * 2


def sequence_parameter_layout(
    dimensions: SequenceModelDimensions,
) -> tuple[ParameterSpec, ...]:
    """Return exact registered parameter names and shapes for a sequence model."""
    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    vocab = dimensions.vocabulary_size
    width = dimensions.model_width
    positions = dimensions.max_sequence_length
    layers = dimensions.num_layers
    heads = dimensions.num_heads
    feedforward = dimensions.feedforward_width
    head_width = width // heads

    layout: list[ParameterSpec] = []

    def add(name: str, *shape: int) -> None:
        layout.append(ParameterSpec(name, tuple(shape)))

    add("embedding.token.weight", vocab, width)
    add("embedding.position.weight", positions, width)

    for layer in range(layers):
        prefix = f"blocks.{layer}"
        add(prefix + ".norm1.gamma", width)
        add(prefix + ".norm1.beta", width)
        if heads == 1:
            # The factory uses SelfAttention for one head, not the
            # MultiHeadSelfAttention wrapper used by multi-head models.
            for projection in ("query", "key", "value", "output"):
                add(f"{prefix}.attention.{projection}.weight", width, width)
                add(f"{prefix}.attention.{projection}.bias", width)
        else:
            for head in range(heads):
                head_prefix = f"{prefix}.attention.heads.{head}"
                for projection in ("query", "key", "value"):
                    add(f"{head_prefix}.{projection}.weight", width, head_width)
                    add(f"{head_prefix}.{projection}.bias", head_width)
                add(f"{head_prefix}.output.weight", head_width, head_width)
                add(f"{head_prefix}.output.bias", head_width)
            add(prefix + ".attention.output.weight", width, width)
            add(prefix + ".attention.output.bias", width)
        add(prefix + ".norm2.gamma", width)
        add(prefix + ".norm2.beta", width)
        add(prefix + ".feedforward_in.weight", width, feedforward)
        add(prefix + ".feedforward_in.bias", feedforward)
        add(prefix + ".feedforward_out.weight", feedforward, width)
        add(prefix + ".feedforward_out.bias", width)

    add("output.weight", width, vocab)
    add("output.bias", vocab)

    result = tuple(layout)
    names = tuple(item.name for item in result)
    if len(names) != len(set(names)):
        raise RuntimeError("parameter layout contains duplicate names")
    if sum(item.numel for item in result) != sequence_parameter_count(dimensions):
        raise RuntimeError("parameter layout does not match the model parameter estimator")
    return result


def validate_safetensors_model_checkpoint(
    directory: str | Path,
    dimensions: SequenceModelDimensions,
) -> dict[str, object]:
    """Verify shard integrity and exact model parameter names, shapes and FP16 size.

    Validation is streaming/non-allocating: no model tensors are instantiated.
    """
    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    manifest = verify_safetensors_sharded_f16(directory)
    expected = {item.name: item for item in sequence_parameter_layout(dimensions)}
    actual: dict[str, tuple[int, ...]] = {}
    target = Path(directory)

    for record in manifest["shards"]:
        with SafeTensorFile(target / record["file"]) as shard:
            for name, spec in shard.tensors.items():
                if name in actual:
                    raise ValueError(f"duplicate checkpoint tensor: {name}")
                actual[name] = spec["shape"]

    expected_names = set(expected)
    actual_names = set(actual)
    missing = sorted(expected_names - actual_names)
    unexpected = sorted(actual_names - expected_names)
    if missing or unexpected:
        raise ValueError(
            f"checkpoint parameter names mismatch; missing={missing}, unexpected={unexpected}"
        )
    mismatched = [
        name for name, item in expected.items() if actual[name] != item.shape
    ]
    if mismatched:
        raise ValueError(f"checkpoint parameter shapes mismatch: {sorted(mismatched)}")

    expected_bytes = sum(item.fp16_bytes for item in expected.values())
    if manifest["metadata"]["total_size"] != expected_bytes:
        raise ValueError("checkpoint FP16 byte count does not match model dimensions")
    return {
        "parameter_count": sum(item.numel for item in expected.values()),
        "weight_bytes": expected_bytes,
        "tensor_count": len(expected),
        "shard_count": len(manifest["shards"]),
        "validated": True,
    }
