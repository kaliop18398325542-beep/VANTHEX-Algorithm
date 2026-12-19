import pytest

from vanthex_algorithm.training.factory import create_sequence_foundation
from vanthex_algorithm.training.model_profile import (
    SequenceModelDimensions,
    estimated_weight_bytes,
    sequence_parameter_count,
    sequence_parameter_layout,
    validate_parameter_shapes,
)
from vanthex_algorithm.training.sequence import sequence_parameter_registry


def test_700mb_profile_parameter_count_and_fp16_size():
    dimensions = SequenceModelDimensions(
        vocabulary_size=32768,
        model_width=1280,
        max_sequence_length=4096,
        num_layers=15,
        num_heads=20,
        feedforward_width=4096,
    )
    layout = sequence_parameter_layout(dimensions)
    assert sum(spec.parameter_count for spec in layout) == 346_234_368
    assert sequence_parameter_count(dimensions) == 346_234_368
    assert estimated_weight_bytes(dimensions) == 692_468_736
    assert len({spec.name for spec in layout}) == len(layout)


def test_layout_matches_actual_factory_parameter_registry():
    dimensions = SequenceModelDimensions(31, 8, 12, 2, 2, 16)
    model = create_sequence_foundation(
        vocabulary_size=dimensions.vocabulary_size,
        model_width=dimensions.model_width,
        max_sequence_length=dimensions.max_sequence_length,
        num_layers=dimensions.num_layers,
        num_heads=dimensions.num_heads,
        feedforward_width=dimensions.feedforward_width,
        seed=11,
    )
    actual = {
        name: parameter.shape
        for name, parameter in sequence_parameter_registry(model).named_parameters()
    }
    expected = {spec.name: spec.shape for spec in sequence_parameter_layout(dimensions)}
    assert actual == expected
    result = validate_parameter_shapes(dimensions, actual)
    assert result["parameter_count"] == sequence_parameter_count(dimensions)
    assert result["weight_bytes_f16"] == estimated_weight_bytes(dimensions)


def test_single_head_layout_matches_single_head_factory_topology():
    dimensions = SequenceModelDimensions(19, 8, 10, 1, 1, 12)
    model = create_sequence_foundation(
        vocabulary_size=19, model_width=8, max_sequence_length=10,
        num_layers=1, num_heads=1, feedforward_width=12, seed=5,
    )
    actual = {
        name: parameter.shape
        for name, parameter in sequence_parameter_registry(model).named_parameters()
    }
    expected = {spec.name: spec.shape for spec in sequence_parameter_layout(dimensions)}
    assert actual == expected
    assert sequence_parameter_count(dimensions) == sum(
        len(parameter.data) for parameter in model.parameters
    )


def test_checkpoint_shape_validator_reports_missing_and_mismatched_tensors():
    dimensions = SequenceModelDimensions(11, 4, 8, 1, 2, 6)
    shapes = {
        spec.name: spec.shape for spec in sequence_parameter_layout(dimensions)
    }
    shapes.pop("output.bias")
    shapes["output.weight"] = (4, 10)
    with pytest.raises(ValueError, match="missing=.*output.bias.*shape_mismatches"):
        validate_parameter_shapes(dimensions, shapes)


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
