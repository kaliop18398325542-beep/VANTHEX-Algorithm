import math

import pytest

from vanthex_algorithm.training import (
    Tensor, combine_multimodal_losses, cross_modal_contrastive_loss,
    feature_reconstruction_loss, temporal_smoothness_loss,
)


def test_feature_reconstruction_loss_has_real_prediction_gradients():
    predictions = Tensor.from_data([[1.0, 3.0], [2.0, 4.0]], requires_grad=True)
    targets = Tensor.from_data([[0.0, 1.0], [2.0, 2.0]])
    loss = feature_reconstruction_loss(predictions, targets)
    assert loss.shape == ()
    assert loss.data[0] == pytest.approx(2.25)
    loss.backward()
    assert predictions.grad == pytest.approx((0.5, 1.0, 0.0, 1.0))


def test_cross_modal_contrastive_loss_is_finite_and_backpropagates():
    left = Tensor.from_data([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], requires_grad=True)
    right = Tensor.from_data([[0.9, 0.1], [0.1, 0.9], [-0.9, 0.1]], requires_grad=True)
    loss = cross_modal_contrastive_loss(left, right, temperature=0.2)
    assert loss.shape == ()
    assert math.isfinite(loss.data[0])
    loss.backward()
    assert left.grad is not None and any(value != 0.0 for value in left.grad)
    assert right.grad is not None and any(value != 0.0 for value in right.grad)


def test_cross_modal_contrastive_loss_rejects_invalid_pairs():
    one = Tensor.from_data([[1.0, 0.0]], requires_grad=True)
    with pytest.raises(ValueError, match="at least two"):
        cross_modal_contrastive_loss(one, one)
    zero = Tensor.from_data([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
    other = Tensor.from_data([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    with pytest.raises(ValueError, match="non-zero norms"):
        cross_modal_contrastive_loss(zero, other)


def test_temporal_smoothness_loss_scales_with_elapsed_time_and_backpropagates():
    sequence = Tensor.from_data([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]], requires_grad=True)
    loss = temporal_smoothness_loss(sequence, (0.0, 2.0, 4.0))
    assert loss.data[0] == pytest.approx(0.5)
    loss.backward()
    assert sequence.grad == pytest.approx((-0.25, 0.0, 0.25, -0.25, 0.0, 0.25))


def test_temporal_smoothness_validates_timestamps():
    sequence = Tensor.from_data([[0.0], [1.0]], requires_grad=True)
    with pytest.raises(ValueError, match="strictly increasing"):
        temporal_smoothness_loss(sequence, (1.0, 1.0))
    with pytest.raises(ValueError, match="match sequence length"):
        temporal_smoothness_loss(sequence, (1.0,))


def test_combined_multimodal_objective_weights_losses_and_backpropagates():
    reconstruction_input = Tensor.from_data([1.0, 3.0], requires_grad=True)
    reconstruction_target = Tensor.from_data([0.0, 1.0])
    reconstruction = feature_reconstruction_loss(
        reconstruction_input, reconstruction_target,
    )
    temporal_input = Tensor.from_data([[0.0], [2.0]], requires_grad=True)
    temporal = temporal_smoothness_loss(temporal_input, (0.0, 2.0))
    combined = combine_multimodal_losses(
        {"reconstruction": reconstruction, "temporal": temporal},
        {"reconstruction": 2.0, "temporal": 0.5},
    )
    assert combined.data[0] == pytest.approx(
        2.0 * reconstruction.data[0] + 0.5 * temporal.data[0]
    )
    combined.backward()
    assert reconstruction_input.grad is not None
    assert temporal_input.grad is not None


def test_combined_multimodal_objective_validates_weights():
    value = Tensor.from_data(1.0, requires_grad=True)
    with pytest.raises(ValueError, match="same objective names"):
        combine_multimodal_losses({"a": value}, {"b": 1.0})
    with pytest.raises(ValueError, match="positive"):
        combine_multimodal_losses({"a": value}, {"a": 0.0})
