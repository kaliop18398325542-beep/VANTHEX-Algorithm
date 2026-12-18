import pytest

from vanthex_algorithm.training import (
    Adam, Tensor, create_multimodal_sequence_foundation,
    load_multimodal_checkpoint, save_multimodal_checkpoint,
    train_multimodal_contrastive_epoch, train_multimodal_contrastive_step,
)
from vanthex_algorithm.training.perception import EncodedModality
from vanthex_algorithm.training.training_state import optimizer_state_dict


def _example(index):
    vision = EncodedModality(
        Tensor.from_data([
            [0.1 * (index + 1) + column * 0.001 for column in range(16)]
        ]),
        (float(index),),
    )
    audio = EncodedModality(
        Tensor.from_data([
            [0.08 * (index + 1) + column * 0.002 for column in range(16)],
            [0.09 * (index + 1) + column * 0.001 for column in range(16)],
        ]),
        (float(index), float(index) + 0.01),
    )
    return {"vision": vision, "audio": audio}


def _model(seed=301):
    return create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=3, num_layers=1,
        feedforward_width=12, num_heads=2, seed=seed,
    )


def test_contrastive_step_updates_shared_and_active_modality_parameters():
    model = _model()
    examples = (_example(0), _example(1), _example(2))
    active = model.parameters_for({
        "vision": examples[0]["vision"].features,
        "audio": examples[0]["audio"].features,
    })
    before = tuple(parameter.data for parameter in active)
    loss = train_multimodal_contrastive_step(
        model, examples, Adam(learning_rate=0.001),
    )
    assert loss >= 0.0
    assert any(parameter.data != old for parameter, old in zip(active, before))
    assert all(parameter.grad is None for parameter in active)


def test_contrastive_epoch_is_reproducible_and_reports_dropped_singleton():
    first_model = _model(307)
    second_model = _model(307)
    first = train_multimodal_contrastive_epoch(
        first_model, tuple(_example(i) for i in range(5)),
        Adam(learning_rate=0.001), batch_size=2, seed=17,
    )
    second = train_multimodal_contrastive_epoch(
        second_model, tuple(_example(i) for i in range(5)),
        Adam(learning_rate=0.001), batch_size=2, seed=17,
    )
    assert first == second
    assert first["steps"] == 2
    assert first["examples"] == 4
    assert first["dropped_examples"] == 1


def test_contrastive_training_rejects_invalid_batches_and_modalities():
    model = _model()
    with pytest.raises(ValueError, match="at least two"):
        train_multimodal_contrastive_step(
            model, (_example(0),), Adam(),
        )
    with pytest.raises(ValueError, match="different"):
        train_multimodal_contrastive_step(
            model, (_example(0), _example(1)), Adam(),
            anchor_modality="vision", positive_modality="vision",
        )
    with pytest.raises(ValueError, match="both paired modalities"):
        train_multimodal_contrastive_step(
            model, ({"vision": _example(0)["vision"]},
                    {"vision": _example(1)["vision"]}), Adam(),
        )



def test_multimodal_checkpoint_restores_weights_optimizer_and_progress(tmp_path):
    model = _model(401)
    examples = (_example(0), _example(1))
    optimizer = Adam(learning_rate=0.001)
    train_multimodal_contrastive_step(model, examples, optimizer)
    expected = tuple(parameter.data for parameter in model.parameters)
    path = tmp_path / "multimodal-resume.json"
    save_multimodal_checkpoint(
        path, model, optimizer, epoch=3, global_step=12,
        metadata={"dataset_fingerprint": "paired-fixture-v1"},
    )

    restored_model = _model(999)
    restored_optimizer = Adam(learning_rate=0.001)
    state = load_multimodal_checkpoint(path, restored_model, restored_optimizer)
    assert tuple(parameter.data for parameter in restored_model.parameters) == expected
    assert state["epoch"] == 3
    assert state["global_step"] == 12
    assert state["metadata"]["dataset_fingerprint"] == "paired-fixture-v1"
    assert optimizer_state_dict(restored_optimizer) == optimizer_state_dict(optimizer)


def test_multimodal_checkpoint_rejects_architecture_mismatch_without_mutation(tmp_path):
    model = _model(409)
    path = tmp_path / "multimodal-resume.json"
    save_multimodal_checkpoint(
        path, model, Adam(learning_rate=0.001), epoch=0, global_step=0,
    )
    incompatible = create_multimodal_sequence_foundation(
        model_width=8, max_sequence_length=4, num_layers=1,
        feedforward_width=12, num_heads=2, seed=410,
    )
    before = tuple(parameter.data for parameter in incompatible.parameters)
    with pytest.raises(ValueError, match="architecture"):
        load_multimodal_checkpoint(path, incompatible, Adam(learning_rate=0.001))
    assert tuple(parameter.data for parameter in incompatible.parameters) == before
