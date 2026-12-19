import pytest

from vanthex_algorithm.training.model_profile import SequenceModelDimensions
from vanthex_algorithm.training.parameter_layout import (
    sequence_parameter_layout,
    validate_safetensors_model_checkpoint,
)
from vanthex_algorithm.training.safetensors_io import save_safetensors_sharded_f16


def tiny_dimensions():
    return SequenceModelDimensions(
        vocabulary_size=7,
        model_width=4,
        max_sequence_length=5,
        num_layers=2,
        num_heads=2,
        feedforward_width=6,
    )


def tensor_payload(layout):
    return {
        item.name: ((0.0,) * item.numel, item.shape)
        for item in layout
    }


def test_layout_is_unique_and_matches_parameter_estimator():
    dimensions = tiny_dimensions()
    layout = sequence_parameter_layout(dimensions)
    assert len({item.name for item in layout}) == len(layout)
    assert sum(item.numel for item in layout) > 0
    assert layout[0].name == "embedding.token.weight"
    assert layout[-1].name == "output.bias"


def test_checkpoint_validation_accepts_exact_layout(tmp_path):
    dimensions = tiny_dimensions()
    layout = sequence_parameter_layout(dimensions)
    save_safetensors_sharded_f16(
        tmp_path, tensor_payload(layout), max_shard_bytes=512
    )
    result = validate_safetensors_model_checkpoint(tmp_path, dimensions)
    assert result["validated"] is True
    assert result["parameter_count"] == sum(item.numel for item in layout)
    assert result["weight_bytes"] == sum(item.fp16_bytes for item in layout)
    assert result["tensor_count"] == len(layout)


def test_checkpoint_validation_rejects_missing_or_unexpected_parameters(tmp_path):
    dimensions = tiny_dimensions()
    layout = sequence_parameter_layout(dimensions)
    payload = tensor_payload(layout)
    payload.pop("output.bias")
    payload["output.extra"] = ((0.0,) * 7, (7,))
    save_safetensors_sharded_f16(tmp_path, payload, max_shard_bytes=512)
    with pytest.raises(ValueError, match="layout mismatch"):
        validate_safetensors_model_checkpoint(tmp_path, dimensions)


def test_checkpoint_validation_rejects_shape_mismatch(tmp_path):
    dimensions = tiny_dimensions()
    payload = tensor_payload(sequence_parameter_layout(dimensions))
    payload["output.bias"] = ((0.0,) * 7, (1, 7))
    save_safetensors_sharded_f16(tmp_path, payload, max_shard_bytes=512)
    with pytest.raises(ValueError, match="shape_mismatches"):
        validate_safetensors_model_checkpoint(tmp_path, dimensions)


def test_single_head_layout_matches_single_head_factory_names():
    dimensions = SequenceModelDimensions(
        vocabulary_size=9,
        model_width=4,
        max_sequence_length=6,
        num_layers=1,
        num_heads=1,
        feedforward_width=8,
    )
    names = {item.name for item in sequence_parameter_layout(dimensions)}
    assert "blocks.0.attention.query.weight" in names
    assert "blocks.0.attention.output.bias" in names
    assert not any(".attention.heads." in name for name in names)


def test_checkpoint_streams_backend_chunks_in_canonical_layout_order(tmp_path):
    from vanthex_algorithm.training.parameter_layout import (
        stream_safetensors_model_checkpoint,
    )

    dimensions = tiny_dimensions()
    layout = sequence_parameter_layout(dimensions)
    save_safetensors_sharded_f16(
        tmp_path, tensor_payload(layout), max_shard_bytes=96
    )
    received = []
    result = stream_safetensors_model_checkpoint(
        tmp_path,
        dimensions,
        lambda name, shape, offset, values: received.append(
            (name, shape, offset, values)
        ),
        chunk_values=3,
    )
    assert result["validated"] is True
    assert result["streamed_tensors"] == len(layout)
    assert result["streamed_values"] == result["parameter_count"]
    assert received[0][0] == layout[0].name
    assert received[-1][0] == layout[-1].name
    assert all(len(item[3]) <= 3 for item in received)
    for spec in layout:
        chunks = [item for item in received if item[0] == spec.name]
        assert chunks[0][2] == 0
        assert sum(len(item[3]) for item in chunks) == spec.numel


def test_checkpoint_stream_rejects_invalid_callback_and_chunk_size(tmp_path):
    from vanthex_algorithm.training.parameter_layout import (
        stream_safetensors_model_checkpoint,
    )

    with pytest.raises(TypeError, match="on_chunk"):
        stream_safetensors_model_checkpoint(tmp_path, tiny_dimensions(), None)
    with pytest.raises(ValueError, match="chunk_values"):
        stream_safetensors_model_checkpoint(
            tmp_path, tiny_dimensions(), lambda *args: None, chunk_values=0
        )
