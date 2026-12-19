import pytest

from vanthex_algorithm.training.model_profile import SequenceModelDimensions
from vanthex_algorithm.training.model_profile import sequence_parameter_layout
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation
from vanthex_algorithm.training.torch_checkpoint import (
    load_torch_training_checkpoint,
    save_torch_training_checkpoint,
)


def make_model(torch):
    dimensions = SequenceModelDimensions(
        vocabulary_size=9,
        model_width=4,
        max_sequence_length=5,
        num_layers=1,
        num_heads=2,
        feedforward_width=8,
    )
    generator = torch.Generator().manual_seed(31)
    weights = {
        spec.name: torch.randn(spec.shape, generator=generator) * 0.02
        for spec in sequence_parameter_layout(dimensions)
    }
    return build_torch_sequence_foundation(weights, dimensions)


def test_torch_training_checkpoint_restores_model_optimizer_and_rng(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(1234)
    model = make_model(torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    # Populate optimizer moments so the test checks more than empty state.
    from vanthex_algorithm.training.torch_weight_backend import train_torch_sequence_step
    train_torch_sequence_step(model, [1, 2, 3], [2, 3, 4], optimizer)
    expected_parameters = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    expected_optimizer = optimizer.state_dict()
    expected_rng = torch.random.get_rng_state().clone()
    checkpoint = tmp_path / "resume.pt"

    saved = save_torch_training_checkpoint(
        checkpoint, model, optimizer, step=17, metadata={"corpus": "fixture-v1"}
    )
    assert saved["step"] == 17
    assert saved["bytes"] == checkpoint.stat().st_size

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    optimizer.param_groups[0]["lr"] = 0.5
    torch.manual_seed(99)

    restored = load_torch_training_checkpoint(checkpoint, model, optimizer)
    assert restored["step"] == 17
    assert restored["metadata"] == {"corpus": "fixture-v1"}
    assert restored["rng_restored"] is True
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    for name, value in model.state_dict().items():
        assert torch.equal(value, expected_parameters[name])
    assert optimizer.param_groups[0]["lr"] == expected_optimizer["param_groups"][0]["lr"]


def test_torch_training_checkpoint_rejects_scheduler_mismatch(tmp_path):
    torch = pytest.importorskip("torch")
    model = make_model(torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checkpoint = tmp_path / "resume.pt"
    save_torch_training_checkpoint(checkpoint, model, optimizer, step=0)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    with pytest.raises(ValueError, match="no scheduler state"):
        load_torch_training_checkpoint(
            checkpoint, model, optimizer, scheduler=scheduler
        )


def test_torch_training_checkpoint_rejects_invalid_step(tmp_path):
    torch = pytest.importorskip("torch")
    model = make_model(torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="non-negative"):
        save_torch_training_checkpoint(
            tmp_path / "bad.pt", model, optimizer, step=-1
        )
