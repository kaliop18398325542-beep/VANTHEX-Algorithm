import pytest

from vanthex_algorithm.training.dataset import SequenceDataset
from vanthex_algorithm.training.model_profile import SequenceModelDimensions, sequence_parameter_layout
from vanthex_algorithm.training.torch_trainer import TorchSequenceTrainer
from vanthex_algorithm.training.torch_training import fit_torch_sequence
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation


def _setup(seed=13):
    torch = pytest.importorskip("torch")
    dimensions = SequenceModelDimensions(
        vocabulary_size=11,
        model_width=4,
        max_sequence_length=5,
        num_layers=1,
        num_heads=2,
        feedforward_width=8,
    )
    generator = torch.Generator().manual_seed(seed)
    weights = {
        spec.name: torch.randn(spec.shape, generator=generator) * 0.02
        for spec in sequence_parameter_layout(dimensions)
    }
    model = build_torch_sequence_foundation(weights, dimensions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = TorchSequenceTrainer(
        model, optimizer, accumulation_steps=2, scheduler=scheduler,
        max_grad_norm=1.0,
    )
    return torch, model, optimizer, trainer


def _datasets():
    train = SequenceDataset(tuple((index * 3 + 1) % 11 for index in range(30)), 3, stride=1)
    validation = SequenceDataset(tuple((index * 5 + 2) % 11 for index in range(15)), 3, stride=2)
    return train, validation


def test_fit_torch_sequence_trains_evaluates_and_checkpoints(tmp_path):
    torch, model, optimizer, trainer = _setup()
    train, validation = _datasets()
    checkpoint = tmp_path / "fit.pt"

    result = fit_torch_sequence(
        model, train, epochs=1, batch_size=2, optimizer=optimizer, trainer=trainer,
        validation_dataset=validation, checkpoint_path=checkpoint, seed=21,
    )

    assert checkpoint.is_file()
    assert result["current_epoch"] == 1
    assert result["epochs_completed"] == 1
    assert result["optimizer_steps"] > 0
    assert result["history"][0]["train"]["tokens"] > 0
    assert result["history"][0]["validation"]["perplexity"] >= 1.0


def test_fit_torch_sequence_resumes_at_next_epoch_boundary(tmp_path):
    torch, model, optimizer, trainer = _setup()
    train, validation = _datasets()
    checkpoint = tmp_path / "resume.pt"
    first = fit_torch_sequence(
        model, train, epochs=1, batch_size=2, optimizer=optimizer, trainer=trainer,
        validation_dataset=validation, checkpoint_path=checkpoint, seed=21,
    )

    _, resumed_model, resumed_optimizer, resumed_trainer = _setup(seed=99)
    second = fit_torch_sequence(
        resumed_model, train, epochs=1, batch_size=2,
        optimizer=resumed_optimizer, trainer=resumed_trainer,
        validation_dataset=validation, checkpoint_path=checkpoint,
        resume_from=checkpoint, seed=21,
    )

    assert second["current_epoch"] == 2
    assert second["epochs_completed"] == 2
    assert second["optimizer_steps"] > first["optimizer_steps"]
    assert len(second["history"]) == 2


def test_fit_torch_sequence_rejects_dataset_mismatch_before_model_restore(tmp_path):
    torch, model, optimizer, trainer = _setup()
    train, validation = _datasets()
    checkpoint = tmp_path / "mismatch.pt"
    fit_torch_sequence(
        model, train, epochs=1, batch_size=2, optimizer=optimizer, trainer=trainer,
        validation_dataset=validation, checkpoint_path=checkpoint, seed=21,
    )

    _, replacement_model, replacement_optimizer, replacement_trainer = _setup(seed=77)
    before = replacement_model.parameter("output.bias").detach().clone()
    other_train = SequenceDataset(tuple((index * 7 + 3) % 11 for index in range(30)), 3)
    with pytest.raises(ValueError, match="train_dataset_fingerprint"):
        fit_torch_sequence(
            replacement_model, other_train, epochs=1, batch_size=2,
            optimizer=replacement_optimizer, trainer=replacement_trainer,
            validation_dataset=validation, resume_from=checkpoint, seed=21,
        )
    assert torch.equal(before, replacement_model.parameter("output.bias").detach())



def test_fit_torch_sequence_rejects_reserved_checkpoint_metadata():
    torch, model, optimizer, trainer = _setup()
    train, _ = _datasets()
    with pytest.raises(ValueError, match="reserved"):
        fit_torch_sequence(
            model, train, epochs=1, batch_size=2, optimizer=optimizer,
            trainer=trainer, checkpoint_metadata={"seed": 999},
        )
