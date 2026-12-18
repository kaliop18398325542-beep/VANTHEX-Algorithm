import pytest

from vanthex_algorithm.training import (
    Adam, Tensor, create_multimodal_sequence_foundation,
    multimodal_sequence_parameter_registry, train_step,
)


def test_multimodal_sequence_projects_and_fuses_variable_length_feature_tokens():
    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=5, num_layers=1,
        feedforward_width=12, num_heads=2, seed=71,
    )
    inputs = {
        "vision": Tensor.from_data([[0.1] * 16, [0.2] * 16], requires_grad=True),
        "audio": Tensor.from_data([[0.3] * 16], requires_grad=True),
        "spatial": Tensor.from_data([[0.4] * 16, [0.5] * 16, [0.6] * 16], requires_grad=True),
    }
    hidden = model(inputs)
    assert hidden.shape == (6, 8)
    pooled = model.mean_pool(hidden)
    assert pooled.shape == (1, 8)
    pooled.sum().backward()
    assert inputs["vision"].grad is not None
    assert inputs["audio"].grad is not None
    assert inputs["spatial"].grad is not None
    assert model.modality_embedding.grad is not None
    assert model.position_embedding.grad is not None


def test_multimodal_sequence_active_parameter_training_and_registry():
    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=4, num_layers=1,
        feedforward_width=12, num_heads=2, seed=73,
    )
    inputs = {
        "vision": Tensor.from_data([[0.1] * 16]),
        "video": Tensor.from_data([[0.2] * 16, [0.3] * 16]),
    }
    before = tuple(parameter.data for parameter in model.parameters_for(inputs))
    loss = model.mean_pool(model(inputs)).sum()
    train_step(loss, model.parameters_for(inputs), Adam(learning_rate=0.001))
    active = model.parameters_for(inputs)
    assert any(parameter.data != old for parameter, old in zip(active, before))
    assert all(parameter.grad is None for parameter in active)

    registry = multimodal_sequence_parameter_registry(model)
    names = dict(registry.named_parameters())
    assert "adapters.vision.weight" in names
    assert "adapters.audio.weight" in names
    assert "embeddings.modality" in names
    assert "embeddings.position" in names


def test_multimodal_sequence_validates_modalities_shapes_and_position_limit():
    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=2, num_layers=1,
        feedforward_width=12, num_heads=2, seed=79,
    )
    with pytest.raises(ValueError, match="non-empty"):
        model({})
    with pytest.raises(ValueError, match="unsupported"):
        model({"lidar": Tensor.from_data([[0.1] * 16])})
    with pytest.raises(ValueError, match="shape"):
        model({"vision": Tensor.from_data([[0.1] * 15])})
    with pytest.raises(ValueError, match="exceeds limit"):
        model({"video": Tensor.from_data([[0.1] * 16] * 3)})
    with pytest.raises(ValueError, match="divisible"):
        create_multimodal_sequence_foundation(
            model_width=7, num_heads=2,
        )


def test_multimodal_validity_mask_excludes_invalid_keys_queries_and_pooling_rows():
    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=4, num_layers=2,
        feedforward_width=12, num_heads=2, seed=83,
    )
    vision = Tensor.from_data([[0.1] * 16, [99.0] * 16, [0.3] * 16], requires_grad=True)
    audio = Tensor.from_data([[0.2] * 16, [0.4] * 16], requires_grad=True)
    masks = {"vision": (True, False, True), "audio": (False, True)}
    hidden = model({"vision": vision, "audio": audio}, validity_masks=masks)
    assert hidden.shape == (5, 8)
    assert all(value == 0.0 for value in hidden.data[8:16])
    assert all(value == 0.0 for value in hidden.data[24:32])
    pooled = model.mean_pool(hidden, token_mask=(True, False, True, False, True))
    assert pooled.shape == (1, 8)
    pooled.sum().backward()
    assert vision.grad is not None
    assert audio.grad is not None
    assert vision.grad[16:32] == (0.0,) * 16
    assert audio.grad[:16] == (0.0,) * 16


def test_multimodal_all_invalid_mask_is_finite_zero_and_pool_rejects_empty():
    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=3, num_layers=1,
        feedforward_width=12, num_heads=2, seed=89,
    )
    hidden = model(
        {"spatial": Tensor.from_data([[0.1] * 16, [0.2] * 16])},
        validity_masks={"spatial": (False, False)},
    )
    assert hidden.data == (0.0,) * 16
    assert all(value == value for value in hidden.data)
    with pytest.raises(ValueError, match="no valid tokens"):
        model.mean_pool(hidden, token_mask=(False, False))
    with pytest.raises(ValueError, match="boolean or 0/1"):
        model.mean_pool(hidden, token_mask=(True, "bad"))


def test_multimodal_validity_mask_validation():
    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=3, num_layers=1,
        feedforward_width=12, num_heads=2, seed=97,
    )
    inputs = {"vision": Tensor.from_data([[0.1] * 16, [0.2] * 16])}
    with pytest.raises(ValueError, match="must contain"):
        model(inputs, validity_masks={"vision": (True,)})
    with pytest.raises(ValueError, match="absent modalities"):
        model(inputs, validity_masks={"audio": (True,)})
    with pytest.raises(ValueError, match="boolean or 0/1"):
        model(inputs, validity_masks={"vision": (True, "yes")})


def test_multimodal_shared_timestamp_encoding_aligns_equal_times_across_modalities():
    from vanthex_algorithm.training.multimodal_sequence import _continuous_time_encoding

    origin = 100.0
    vision_time = _continuous_time_encoding((100.0, 101.0), 8, origin)
    audio_time = _continuous_time_encoding((100.0, 100.5), 8, origin)
    assert vision_time.data[:8] == audio_time.data[:8]
    assert vision_time.data[8:16] != audio_time.data[8:16]


def test_multimodal_timestamp_inputs_require_complete_finite_monotonic_sequences():
    model = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=3, num_layers=1,
        feedforward_width=12, num_heads=2, seed=101,
    )
    inputs = {
        "vision": Tensor.from_data([[0.1] * 16, [0.2] * 16]),
        "audio": Tensor.from_data([[0.3] * 16]),
    }
    hidden = model(
        inputs,
        timestamps={"vision": (10.0, 10.04), "audio": (10.02,)},
    )
    assert hidden.shape == (3, 8)
    with pytest.raises(ValueError, match="every present modality"):
        model(inputs, timestamps={"vision": (10.0, 10.1)})
    with pytest.raises(ValueError, match="sequence length"):
        model(inputs, timestamps={"vision": (10.0,), "audio": (10.02,)})
    with pytest.raises(ValueError, match="non-decreasing"):
        model(inputs, timestamps={"vision": (10.1, 10.0), "audio": (10.02,)})
    with pytest.raises(ValueError, match="finite numeric seconds"):
        model(inputs, timestamps={"vision": (10.0, float("nan")), "audio": (10.02,)})
