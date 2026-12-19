"""Explicit persistent-memory estimates for sequence inference and training.

These estimates cover parameter storage, KV cache and optimizer state only.
They intentionally exclude activations, temporary workspaces, allocator
fragmentation, framework overhead and communication buffers.
"""
from __future__ import annotations

from dataclasses import dataclass

from .model_profile import SequenceModelDimensions, sequence_parameter_count


@dataclass(frozen=True)
class SequenceMemoryEstimate:
    parameter_count: int
    weight_bytes: int
    kv_cache_bytes: int
    inference_persistent_bytes: int
    gradient_bytes: int
    optimizer_state_bytes: int
    master_weight_bytes: int
    training_persistent_bytes: int
    excluded: tuple[str, ...] = (
        "activations",
        "temporary workspaces",
        "allocator fragmentation",
        "framework/runtime overhead",
        "distributed communication buffers",
    )


def estimate_sequence_memory(
    dimensions: SequenceModelDimensions,
    *,
    batch_size: int = 1,
    sequence_length: int | None = None,
    weight_bytes_per_parameter: int = 2,
    kv_bytes_per_element: int = 2,
    gradient_bytes_per_parameter: int = 4,
    optimizer_state_bytes_per_parameter: int = 8,
    master_weight_bytes_per_parameter: int = 4,
    include_adam_state: bool = True,
    include_master_weights: bool = True,
) -> SequenceMemoryEstimate:
    """Estimate persistent memory with explicit dtype/state assumptions.

    Adam state defaults to two FP32 moments (8 bytes/parameter). An optional
    FP32 master copy is counted separately. KV cache uses K and V for every
    layer, request, token and model-width element.
    """
    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if sequence_length is None:
        sequence_length = dimensions.max_sequence_length
    if (not isinstance(sequence_length, int) or isinstance(sequence_length, bool)
            or sequence_length <= 0 or sequence_length > dimensions.max_sequence_length):
        raise ValueError("sequence_length must be within the model context limit")

    byte_values = {
        "weight_bytes_per_parameter": weight_bytes_per_parameter,
        "kv_bytes_per_element": kv_bytes_per_element,
        "gradient_bytes_per_parameter": gradient_bytes_per_parameter,
        "optimizer_state_bytes_per_parameter": optimizer_state_bytes_per_parameter,
        "master_weight_bytes_per_parameter": master_weight_bytes_per_parameter,
    }
    for name, value in byte_values.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    parameters = sequence_parameter_count(dimensions)
    weight_bytes = parameters * weight_bytes_per_parameter
    kv_bytes = (
        2 * dimensions.num_layers * batch_size * sequence_length
        * dimensions.model_width * kv_bytes_per_element
    )
    gradient_bytes = parameters * gradient_bytes_per_parameter
    optimizer_bytes = (
        parameters * optimizer_state_bytes_per_parameter if include_adam_state else 0
    )
    master_bytes = (
        parameters * master_weight_bytes_per_parameter if include_master_weights else 0
    )
    return SequenceMemoryEstimate(
        parameter_count=parameters,
        weight_bytes=weight_bytes,
        kv_cache_bytes=kv_bytes,
        inference_persistent_bytes=weight_bytes + kv_bytes,
        gradient_bytes=gradient_bytes,
        optimizer_state_bytes=optimizer_bytes,
        master_weight_bytes=master_bytes,
        training_persistent_bytes=(
            weight_bytes + gradient_bytes + optimizer_bytes + master_bytes
        ),
    )
