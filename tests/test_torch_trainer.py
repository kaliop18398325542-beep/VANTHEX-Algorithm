import pytest

from vanthex_algorithm.training.model_profile import SequenceModelDimensions, sequence_parameter_layout
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation
from vanthex_algorithm.training.torch_trainer import TorchSequenceTrainer


def make_model(torch):
    dimensions = SequenceModelDimensions(
        vocabulary_size=9,
        model_width=4,
        max_sequence_length=5,
        num_layers=1,
        num_heads=2,
        feedforward_width=8,
    )
    generator = torch.Generator().manual_seed(73)
    weights = {
        spec.name: torch.randn(spec.shape, generator=generator) * 0.02
        for spec in sequence_parameter_layout(dimensions)
    }
    return build_torch_sequence_foundation(weights, dimensions)


def test_gradient_accumulation_updates_only_at_boundary():
    torch = pytest.importorskip("torch")
    model = make_model(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    trainer = TorchSequenceTrainer(model, optimizer, accumulation_steps=2)
    before = model.parameter("output.bias").detach().clone()

    first = trainer.train_batch([1, 2, 3], [2, 3, 4])
    assert first["optimizer_updated"] is False
    assert torch.equal(before, model.parameter("output.bias").detach())

    second = trainer.train_batch([2, 3, 4], [3, 4, 5])
    assert second["optimizer_updated"] is True
    assert second["optimizer_steps"] == 1
    assert second["micro_steps"] == 2
    assert not torch.equal(before, model.parameter("output.bias").detach())


def test_flush_applies_partial_accumulation_window():
    torch = pytest.importorskip("torch")
    model = make_model(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    trainer = TorchSequenceTrainer(model, optimizer, accumulation_steps=4)
    before = model.parameter("output.bias").detach().clone()

    trainer.train_batch([1, 2, 3], [2, 3, 4])
    flushed = trainer.flush()
    assert flushed["optimizer_updated"] is True
    assert flushed["optimizer_steps"] == 1
    assert not torch.equal(before, model.parameter("output.bias").detach())
    assert trainer.flush()["optimizer_updated"] is False


def test_cpu_bfloat16_autocast_training_step():
    torch = pytest.importorskip("torch")
    model = make_model(torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = TorchSequenceTrainer(
        model, optimizer, autocast_dtype=torch.bfloat16, accumulation_steps=1
    )
    result = trainer.train_batch([1, 2, 3], [2, 3, 4])
    assert result["optimizer_updated"] is True
    assert result["loss"] > 0
    assert result["grad_norm"] > 0


def test_trainer_rejects_bad_accumulation_configuration():
    torch = pytest.importorskip("torch")
    model = make_model(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="accumulation_steps"):
        TorchSequenceTrainer(model, optimizer, accumulation_steps=0)


def test_epoch_loop_consumes_batches_and_flushes_tail():
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_trainer import train_torch_sequence_epoch

    model = make_model(torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = TorchSequenceTrainer(model, optimizer, accumulation_steps=2)
    result = train_torch_sequence_epoch(
        trainer,
        [
            ([1, 2, 3], [2, 3, 4]),
            ([2, 3, 4], [3, 4, 5]),
            ([3, 4, 5], [4, 5, 6]),
        ],
    )
    assert result["batches"] == 3
    assert result["tokens"] == 9
    assert result["mean_loss"] > 0
    assert result["optimizer_steps"] == 2
    assert result["final_optimizer_updated"] is True


def test_accumulation_matches_token_weighted_combined_batch_for_uneven_microbatches():
    torch = pytest.importorskip("torch")
    import copy

    accumulated_model = make_model(torch)
    combined_model = copy.deepcopy(accumulated_model)
    accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.03)
    combined_optimizer = torch.optim.SGD(combined_model.parameters(), lr=0.03)
    accumulated = TorchSequenceTrainer(
        accumulated_model, accumulated_optimizer, accumulation_steps=2, max_grad_norm=None
    )
    combined = TorchSequenceTrainer(
        combined_model, combined_optimizer, accumulation_steps=1, max_grad_norm=None
    )

    # The first microbatch has one sequence; the second has three. Averaging
    # microbatch means would weight these examples incorrectly.
    first_x = torch.tensor([[1, 2, 3]])
    first_y = torch.tensor([[2, 3, 4]])
    second_x = torch.tensor([[2, 3, 4], [3, 4, 5], [4, 5, 6]])
    second_y = torch.tensor([[3, 4, 5], [4, 5, 6], [5, 6, 7]])
    accumulated.train_batch(first_x, first_y)
    accumulated.train_batch(second_x, second_y)
    combined.train_batch(torch.cat([first_x, second_x]), torch.cat([first_y, second_y]))

    for actual, expected in zip(accumulated_model.parameters(), combined_model.parameters()):
        assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-6)


def test_validation_is_token_weighted_and_restores_model_mode():
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_trainer import evaluate_torch_sequence_epoch

    model = make_model(torch)
    model.train()
    batches = [
        ([1, 2, 3], [2, 3, 4]),
        ([[2, 3, 4], [3, 4, 5]], [[3, 4, 5], [4, 5, 6]]),
    ]
    result = evaluate_torch_sequence_epoch(model, batches)
    assert result["batches"] == 2
    assert result["tokens"] == 9
    assert result["mean_loss"] > 0
    assert result["perplexity"] > 1
    assert model.training is True


def test_validation_restores_eval_mode_and_rejects_bad_batches():
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_trainer import evaluate_torch_sequence_epoch

    model = make_model(torch)
    model.eval()
    with pytest.raises(ValueError, match="pair"):
        evaluate_torch_sequence_epoch(model, [([1, 2],)])
    assert model.training is False



def test_native_pytorch_scheduler_advances_after_optimizer_update():
    torch = pytest.importorskip("torch")
    model = make_model(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    trainer = TorchSequenceTrainer(
        model, optimizer, accumulation_steps=1, scheduler=scheduler
    )
    result = trainer.train_batch([1, 2, 3], [2, 3, 4])
    assert result["optimizer_updated"] is True
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert result["learning_rate"] == pytest.approx(0.05)
