"""Parameter and checkpoint-size estimates for VANTHEX sequence models.

The estimator mirrors the current SequenceFoundation parameter topology. It
does not allocate tensors or imply that a model has been trained.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SequenceModelDimensions:
    vocabulary_size: int
    model_width: int
    max_sequence_length: int
    num_layers: int
    num_heads: int
    feedforward_width: int

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.model_width % self.num_heads:
            raise ValueError("model_width must be divisible by num_heads")


def sequence_parameter_count(dimensions: SequenceModelDimensions) -> int:
    """Count parameters in the current untied, learned-position model."""
    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    d = dimensions.model_width
    h = dimensions.num_heads
    f = dimensions.feedforward_width
    vocab = dimensions.vocabulary_size
    positions = dimensions.max_sequence_length
    block_parameters = 4 * d * d + (d * d // h) + 2 * d * f + f + 10 * d
    return (
        dimensions.num_layers * block_parameters
        + vocab * d
        + positions * d
        + d * vocab + vocab
    )


def estimated_weight_bytes(
    dimensions: SequenceModelDimensions, *, bytes_per_parameter: int = 2
) -> int:
    """Return uncompressed parameter storage; optimizer state is excluded."""
    if (not isinstance(bytes_per_parameter, int)
            or isinstance(bytes_per_parameter, bool)
            or bytes_per_parameter <= 0):
        raise ValueError("bytes_per_parameter must be a positive integer")
    return sequence_parameter_count(dimensions) * bytes_per_parameter
