import json
import pytest

from vanthex_algorithm.training import (
    AdamW, AutogradTensor as Tensor, TrainingLoop, MiniBatchSampler,
    create_training_checkpoint, restore_training_checkpoint,
)


def test_full_checkpoint_restores_weights_optimizer_and_sampler():
    weight = Tensor(0.0, requires_grad=True)
    sampler = MiniBatchSampler(9, 3, seed=42)
    loop = TrainingLoop(AdamW(learning_rate=0.05, weight_decay=0.0))
    loop.train_batch(2.0, lambda target: (weight - target) ** 2, [weight])
    list(sampler)
    checkpoint = create_training_checkpoint([weight], loop, sampler)
    # Checkpoint payload is JSON-compatible.
    checkpoint = json.loads(json.dumps(checkpoint))

    expected_weight = Tensor(weight.item(), requires_grad=True)
    expected_sampler = MiniBatchSampler(9, 3, seed=42)
    expected_sampler.load_state_dict(sampler.state_dict())
    expected_loop = TrainingLoop(AdamW(learning_rate=0.05, weight_decay=0.0))
    expected_loop.load_state_dict(loop.state_dict())
    expected_loop.train_batch(2.0, lambda target: (expected_weight - target) ** 2, [expected_weight])
    expected_next_batches = list(expected_sampler)

    restored_weight = Tensor(-99.0, requires_grad=True)
    restored_sampler = MiniBatchSampler(9, 3, seed=42)
    restored_loop = TrainingLoop(AdamW(learning_rate=0.05, weight_decay=0.0))
    restore_training_checkpoint(checkpoint, [restored_weight], restored_loop, restored_sampler)
    assert restored_weight.item() == pytest.approx(weight.item())
    restored_loop.train_batch(2.0, lambda target: (restored_weight - target) ** 2, [restored_weight])
    assert restored_weight.item() == pytest.approx(expected_weight.item())
    assert list(restored_sampler) == expected_next_batches


def test_checkpoint_restore_validates_before_mutating_parameters():
    weight = Tensor(1.0, requires_grad=True)
    loop = TrainingLoop(AdamW())
    sampler = MiniBatchSampler(4, 2)
    checkpoint = create_training_checkpoint([weight], loop, sampler)
    checkpoint["parameters"][0]["shape"] = [2]
    before = weight.item()
    with pytest.raises(ValueError):
        restore_training_checkpoint(checkpoint, [weight], loop, sampler)
    assert weight.item() == before
