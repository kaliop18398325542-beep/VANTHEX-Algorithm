"""Safetensors checkpoint validation and bounded-memory model weight streaming."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .model_profile import (
    SequenceModelDimensions,
    SequenceParameterSpec as ParameterSpec,
    sequence_parameter_layout,
    validate_parameter_shapes,
)
from .safetensors_io import SafeTensorFile, verify_safetensors_sharded_f16


def _validated_checkpoint_manifest(
    directory: str | Path,
    dimensions: SequenceModelDimensions,
) -> tuple[dict[str, object], dict[str, object]]:
    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    manifest = verify_safetensors_sharded_f16(directory)
    actual: dict[str, tuple[int, ...]] = {}
    target = Path(directory)
    for record in manifest["shards"]:
        with SafeTensorFile(target / record["file"]) as shard:
            for name, spec in shard.tensors.items():
                if name in actual:
                    raise ValueError(f"duplicate checkpoint tensor: {name}")
                actual[name] = spec["shape"]
    validated = validate_parameter_shapes(dimensions, actual)
    expected_bytes = validated["weight_bytes_f16"]
    if manifest["metadata"]["total_size"] != expected_bytes:
        raise ValueError("checkpoint FP16 byte count does not match model dimensions")
    summary = {
        "parameter_count": validated["parameter_count"],
        "weight_bytes": expected_bytes,
        "tensor_count": validated["tensor_count"],
        "shard_count": len(manifest["shards"]),
        "validated": True,
    }
    return manifest, summary


def validate_safetensors_model_checkpoint(
    directory: str | Path,
    dimensions: SequenceModelDimensions,
) -> dict[str, object]:
    """Verify shard integrity and exact model parameter names, shapes and FP16 size."""
    _, summary = _validated_checkpoint_manifest(directory, dimensions)
    return summary

def stream_safetensors_model_checkpoint(
    directory: str | Path,
    dimensions: SequenceModelDimensions,
    on_chunk: Callable[[str, tuple[int, ...], int, tuple[float, ...]], None],
    *,
    chunk_values: int = 8192,
) -> dict[str, object]:
    """Stream validated model tensors to a backend callback in bounded chunks.

    on_chunk(name, shape, element_offset, values) is called in canonical model
    layout order. The callback should copy each chunk into its destination tensor
    immediately; this function never constructs a complete model tensor.
    The callback is synchronous and must not retain chunks for bounded memory.
    """
    if not callable(on_chunk):
        raise TypeError("on_chunk must be callable")
    if (not isinstance(chunk_values, int) or isinstance(chunk_values, bool)
            or chunk_values <= 0):
        raise ValueError("chunk_values must be a positive integer")

    manifest, summary = _validated_checkpoint_manifest(directory, dimensions)
    target = Path(directory)
    layout = sequence_parameter_layout(dimensions)
    layout_order = {spec.name: index for index, spec in enumerate(layout)}
    expected_counts = {spec.name: spec.parameter_count for spec in layout}
    names_by_shard: dict[str, list[str]] = {}
    for name, filename in manifest["weight_map"].items():
        names_by_shard.setdefault(filename, []).append(name)

    streamed_tensors = 0
    streamed_values = 0
    for record in manifest["shards"]:
        filename = record["file"]
        names = sorted(names_by_shard[filename], key=layout_order.__getitem__)
        with SafeTensorFile(target / filename) as shard:
            for name in names:
                shape = shard.tensors[name]["shape"]
                offset = 0
                for values in shard.iter_tensor(name, chunk_values=chunk_values):
                    on_chunk(name, shape, offset, values)
                    offset += len(values)
                    streamed_values += len(values)
                if offset != expected_counts[name]:
                    raise ValueError(f"incomplete streamed tensor: {name}")
                streamed_tensors += 1

    if streamed_tensors != summary["tensor_count"]:
        raise ValueError("streamed tensor count does not match validated checkpoint")
    if streamed_values != summary["parameter_count"]:
        raise ValueError("streamed value count does not match validated checkpoint")
    return {
        **summary,
        "streamed_tensors": streamed_tensors,
        "streamed_values": streamed_values,
        "chunk_values": chunk_values,
    }
