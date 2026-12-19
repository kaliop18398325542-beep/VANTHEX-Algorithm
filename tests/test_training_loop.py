import pytest

from vanthex_algorithm.training import AdamW, AutogradSGD as SGD, AutogradTensor as Tensor, TrainingLoop
from vanthex_algorithm.training.batching import MiniBatchSampler


def test_sampler_covers_indices_and_reproduces_epoch_sequence():
    left, right = MiniBatchSampler(11, 4, seed=17), MiniBatchSampler(11, 4, seed=17)
    first = list(left)
    assert first == list(right)
    sampler = MiniBatchSampler(11, 4, seed=17)
    assert list(sampler) == first
    next_epoch = list(sampler)
    replay = MiniBatchSampler(11, 4, seed=17)
    list(replay)
    assert list(replay) == next_epoch
    assert sorted(i for batch in first for i in batch) == list(range(11))


def test_sampler_drop_last_and_state_restore():
    sampler = MiniBatchSampler(10, 4, seed=3, drop_last=True)
    assert len(sampler) == 2
    assert sum(map(len, list(sampler))) == 8
    state = sampler.state_dict()
    expected = list(sampler)
    restored = MiniBatchSampler(10, 4, seed=3, drop_last=True)
    restored.load_state_dict(state)
    assert list(restored) == expected


def test_training_loop_updates_scalar_parameter_and_reduces_loss():
    weight = Tensor(0.0, requires_grad=True)
    loop = TrainingLoop(SGD(learning_rate=0.1), max_grad_norm=10.0)
    results = loop.fit([2.0] * 20, lambda target: (weight - float(target)) ** 2, [weight])
    assert len(results) == 20
    assert results[-1].loss < results[0].loss
    assert weight.item() == pytest.approx(2.0, abs=0.03)
    assert results[-1].step == 20


def test_adamw_state_checkpoint_round_trip():
    weight = Tensor(0.0, requires_grad=True)
    loop = TrainingLoop(AdamW(learning_rate=0.05, weight_decay=0.0))
    loop.train_batch(3.0, lambda target: (weight - target) ** 2, [weight])
    checkpoint = loop.state_dict()
    restored_weight = Tensor(weight.item(), requires_grad=True)
    restored = TrainingLoop(AdamW(learning_rate=0.05, weight_decay=0.0))
    restored.load_state_dict(checkpoint)
    restored.train_batch(3.0, lambda target: (restored_weight - target) ** 2, [restored_weight])
    assert restored.step_count == 2
    assert restored.state_dict()["states"][0]["step"] == 2


def test_global_gradient_clipping_across_parameters():
    left, right = Tensor(3.0, requires_grad=True), Tensor(4.0, requires_grad=True)
    loop = TrainingLoop(SGD(learning_rate=0.1), max_grad_norm=2.0)
    result = loop.train_batch(None, lambda _: left * 3.0 + right * 4.0, [left, right])
    assert result.gradient_norm == pytest.approx(5.0)
    assert left.item() == pytest.approx(2.88)
    assert right.item() == pytest.approx(3.84)


def test_training_loop_rejects_invalid_loss_and_duplicate_parameters():
    weight = Tensor(1.0, requires_grad=True)
    loop = TrainingLoop(SGD())
    with pytest.raises(ValueError):
        loop.train_batch(None, lambda _: Tensor(1.0), [weight])
    with pytest.raises(ValueError):
        loop.train_batch(None, lambda _: weight * weight, [weight, weight])
