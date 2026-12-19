import pytest

from vanthex_algorithm.training.model_profile import (
    SequenceModelDimensions,
    estimated_weight_bytes,
    sequence_parameter_count,
)


def test_700mb_profile_parameter_count_and_fp16_size():
    dimensions = SequenceModelDimensions(
        vocabulary_size=32768,
        model_width=1280,
        max_sequence_length=4096,
        num_layers=15,
        num_heads=20,
        feedforward_width=4096,
    )
    assert sequence_parameter_count(dimensions) == 346_234_368
    assert estimated_weight_bytes(dimensions) == 692_468_736


def test_model_dimensions_require_head_divisibility():
    with pytest.raises(ValueError, match="divisible"):
        SequenceModelDimensions(100, 30, 128, 2, 4, 64)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_dimensions_must_be_positive_integers(value):
    with pytest.raises(ValueError):
        SequenceModelDimensions(value, 32, 128, 2, 4, 64)


def test_bytes_per_parameter_validation():
    dimensions = SequenceModelDimensions(100, 32, 128, 2, 4, 64)
    with pytest.raises(ValueError, match="bytes_per_parameter"):
        estimated_weight_bytes(dimensions, bytes_per_parameter=0)
