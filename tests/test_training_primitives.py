import math

import pytest

from vanthex_algorithm.training import (
    AdamW, AdamWState, SGD, clip_grad_norm,
    cross_entropy_from_logits, mean_squared_error,
)


def test_mean_squared_error():
    assert mean_squared_error([1, 3], [2, 1]) == pytest.approx(2.5)


def test_cross_entropy_logits_is_numerically_stable():
    assert math.isfinite(cross_entropy_from_logits([10000, 9999, -10000], 0))
    assert cross_entropy_from_logits([2, 1], 0) < cross_entropy_from_logits([2, 1], 1)


def test_losses_reject_bad_shapes_and_targets():
    with pytest.raises(ValueError):
        mean_squared_error([1], [1, 2])
    with pytest.raises(ValueError):
        cross_entropy_from_logits([1, 2], 3)


def test_gradient_clipping_preserves_direction_and_caps_norm():
    clipped, original_norm = clip_grad_norm([3, 4], 2)
    assert original_norm == pytest.approx(5)
    assert math.sqrt(sum(value * value for value in clipped)) == pytest.approx(2)
    assert clipped == pytest.approx([1.2, 1.6])


def test_sgd_step_with_decoupled_parameter_vector_contract():
    assert SGD(learning_rate=0.1).step([1, 2], [0.5, -1]) == pytest.approx([0.95, 2.1])


def test_adamw_first_step_and_state_progression():
    optimizer = AdamW(learning_rate=0.1, weight_decay=0)
    first, state = optimizer.step([1.0, -1.0], [0.5, -0.5])
    assert first == pytest.approx([0.9, -0.9])
    second, next_state = optimizer.step(first, [0.5, -0.5], state)
    assert second[0] < first[0]
    assert next_state.step == 2
    assert next_state.first_moment != state.first_moment


def test_adamw_rejects_mismatched_state_dimensions():
    with pytest.raises(ValueError):
        AdamW().step([1, 2], [1, 1], AdamWState(1, [0], [0]))
