import math
import pytest

from vanthex_algorithm.training import (
    Adam, SGD, clip_grad_norm, cross_entropy_from_logits,
    linear_warmup_cosine, mean_squared_error, softmax,
)


def test_softmax_is_stable_and_normalized():
    result = softmax((1000.0, 1001.0, 999.0))
    assert sum(result) == pytest.approx(1.0)
    assert result[1] > result[0] > result[2]


def test_cross_entropy_from_logits_matches_expected():
    assert cross_entropy_from_logits((0.0, 0.0), 0) == pytest.approx(math.log(2))


def test_losses_validate_shapes():
    assert mean_squared_error((1, 3), (2, 1)) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        mean_squared_error((1,), (1, 2))


def test_gradient_norm_clipping():
    clipped, original = clip_grad_norm((3.0, 4.0), 1.0)
    assert original == pytest.approx(5.0)
    assert math.sqrt(sum(x*x for x in clipped)) == pytest.approx(1.0)


def test_sgd_and_adam_update_parameters():
    sgd = SGD(learning_rate=0.1)
    assert sgd.step((1.0, 2.0), (0.5, -0.5)) == pytest.approx((0.95, 2.05))
    adam = Adam(learning_rate=0.01)
    updated = adam.step((1.0, 2.0), (0.5, -0.5))
    assert updated[0] < 1.0
    assert updated[1] > 2.0


def test_adam_reset_clears_state():
    adam = Adam()
    adam.step((1.0,), (0.1,))
    adam.reset()
    assert adam._step_count == 0


def test_warmup_cosine_schedule():
    assert linear_warmup_cosine(0, 100, warmup_steps=10, peak_lr=1.0) == 0.0
    assert linear_warmup_cosine(10, 100, warmup_steps=10, peak_lr=1.0) == 1.0
    assert linear_warmup_cosine(100, 100, warmup_steps=10, peak_lr=1.0) == 0.0


def test_invalid_numeric_values_rejected():
    with pytest.raises(ValueError):
        softmax((1.0, float("nan")))
    with pytest.raises(ValueError):
        Adam(learning_rate=0.0)
