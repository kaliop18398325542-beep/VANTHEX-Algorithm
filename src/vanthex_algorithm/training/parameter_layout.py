"""Safetensors checkpoint validation against the canonical model profile layout."""
from __future__ import annotations

from pathlib import Path

from .model_profile import (
    SequenceModelDimensions,
    SequenceParameterSpec as ParameterSpec,
    sequence_parameter_layout,
    validate_parameter_shapes,
)
from .safetensors_io import SafeTensorFile, verify_safetensors_sharded_f16


def validate_safetensors_model_checkpoint(
    directory: str | Path,
    dimensions: SequenceModelDimensions,
) -> dict[str, object]:
    """Verify shard integrity and exact model parameter names, shapes and FP16 size.

    Validation is streaming/non-allocating: no model tensors are instantiated.
    The canonical layout handles both single-head and multi-head factory paths.
    """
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
    return {
        "parameter_count": validated["parameter_count"],
        "weight_bytes": expected_bytes,
        "tensor_count": validated["tensor_count"],
        "shard_count": len(manifest["shards"]),
        "validated": True,
    }
