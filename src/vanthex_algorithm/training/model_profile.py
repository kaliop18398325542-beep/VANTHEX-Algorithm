"""Parameter layout and checkpoint-size estimates for VANTHEX sequence models.

The planner mirrors the current SequenceFoundation parameter registry without
allocating tensors. It can be used to validate a checkpoint's tensor names and
shapes before attempting to load model weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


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


@dataclass(frozen=True)
class SequenceParameterSpec:
    """One named parameter in the stable SequenceFoundation registry."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "F16"

    @property
    def parameter_count(self) -> int:
        count = 1
        for dimension in self.shape:
            count *= dimension
        return count

    @property
    def storage_bytes(self) -> int:
        if self.dtype != "F16":
            raise ValueError("only F16 storage is currently planned")
        return self.parameter_count * 2

    @property
    def numel(self) -> int:
        """Compatibility alias used by checkpoint layout consumers."""
        return self.parameter_count

    @property
    def fp16_bytes(self) -> int:
        """Compatibility alias for the planned FP16 storage size."""
        return self.storage_bytes


def sequence_parameter_layout(
    dimensions: SequenceModelDimensions,
) -> tuple[SequenceParameterSpec, ...]:
    """Return the exact named tensor layout used by sequence_parameter_registry."""
    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    d = dimensions.model_width
    h = dimensions.num_heads
    f = dimensions.feedforward_width
    vocab = dimensions.vocabulary_size
    positions = dimensions.max_sequence_length
    specs: list[SequenceParameterSpec] = []

    def add(name: str, *shape: int) -> None:
        specs.append(SequenceParameterSpec(name, tuple(shape)))

    add("embedding.token.weight", vocab, d)
    add("embedding.position.weight", positions, d)
    head_width = d // h

    for index in range(dimensions.num_layers):
        prefix = f"blocks.{index}"
        add(prefix + ".norm1.gamma", d)
        add(prefix + ".norm1.beta", d)
        if h == 1:
            # The factory uses a single SelfAttention, with four full-width
            # projections and no separate MultiHeadSelfAttention output layer.
            for projection in ("query", "key", "value", "output"):
                add(prefix + ".attention." + projection + ".weight", d, d)
                add(prefix + ".attention." + projection + ".bias", d)
        else:
            for head_index in range(h):
                head_prefix = prefix + f".attention.heads.{head_index}"
                for projection in ("query", "key", "value"):
                    add(head_prefix + "." + projection + ".weight", d, head_width)
                    add(head_prefix + "." + projection + ".bias", head_width)
                add(head_prefix + ".output.weight", head_width, head_width)
                add(head_prefix + ".output.bias", head_width)
            add(prefix + ".attention.output.weight", d, d)
            add(prefix + ".attention.output.bias", d)
        add(prefix + ".norm2.gamma", d)
        add(prefix + ".norm2.beta", d)
        add(prefix + ".feedforward_in.weight", d, f)
        add(prefix + ".feedforward_in.bias", f)
        add(prefix + ".feedforward_out.weight", f, d)
        add(prefix + ".feedforward_out.bias", d)

    add("output.weight", d, vocab)
    add("output.bias", vocab)
    return tuple(specs)


def sequence_parameter_count(dimensions: SequenceModelDimensions) -> int:
    """Count parameters in the current untied, learned-position model."""
    return sum(spec.parameter_count for spec in sequence_parameter_layout(dimensions))


def estimated_weight_bytes(
    dimensions: SequenceModelDimensions, *, bytes_per_parameter: int = 2
) -> int:
    """Return uncompressed parameter storage; optimizer state is excluded."""
    if (not isinstance(bytes_per_parameter, int)
            or isinstance(bytes_per_parameter, bool)
            or bytes_per_parameter <= 0):
        raise ValueError("bytes_per_parameter must be a positive integer")
    return sequence_parameter_count(dimensions) * bytes_per_parameter


def validate_parameter_shapes(
    dimensions: SequenceModelDimensions,
    tensor_shapes: Mapping[str, Sequence[int]],
) -> dict[str, object]:
    """Compare checkpoint tensor names/shapes with the planned model layout.

    The function is metadata-only: it does not allocate or decode tensor data.
    """
    if not isinstance(tensor_shapes, Mapping):
        raise TypeError("tensor_shapes must be a mapping of names to shapes")
    expected = {spec.name: spec.shape for spec in sequence_parameter_layout(dimensions)}
    actual = {}
    for name, shape in tensor_shapes.items():
        if not isinstance(name, str):
            raise ValueError("tensor names must be strings")
        try:
            normalized = tuple(shape)
        except TypeError as exc:
            raise ValueError(f"invalid shape for tensor {name!r}") from exc
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
               for value in normalized):
            raise ValueError(f"invalid shape for tensor {name!r}")
        actual[name] = normalized

    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = {
        name: {"expected": expected[name], "actual": actual[name]}
        for name in sorted(set(expected) & set(actual))
        if expected[name] != actual[name]
    }
    if missing or unexpected or mismatched:
        raise ValueError(
            "checkpoint layout mismatch: "
            f"missing={missing}, unexpected={unexpected}, shape_mismatches={mismatched}"
        )
    return {
        "tensor_count": len(expected),
        "parameter_count": sum(
            SequenceParameterSpec(name, shape).parameter_count
            for name, shape in expected.items()
        ),
        "weight_bytes_f16": sum(
            SequenceParameterSpec(name, shape).storage_bytes
            for name, shape in expected.items()
        ),
    }
