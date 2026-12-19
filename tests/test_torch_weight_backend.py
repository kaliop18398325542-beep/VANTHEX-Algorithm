import pytest

from vanthex_algorithm.training.model_profile import SequenceModelDimensions
from vanthex_algorithm.training.model_profile import sequence_parameter_layout
from vanthex_algorithm.training.safetensors_io import save_safetensors_sharded_f16
from vanthex_algorithm.training.torch_weight_backend import (
    TorchWeightStore,
    load_torch_safetensors_checkpoint,
)


def tiny_dimensions():
    return SequenceModelDimensions(
        vocabulary_size=7,
        model_width=4,
        max_sequence_length=5,
        num_layers=1,
        num_heads=2,
        feedforward_width=6,
    )


def test_torch_backend_loads_streamed_fp16_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    dimensions = tiny_dimensions()
    layout = sequence_parameter_layout(dimensions)
    payload = {
        spec.name: (tuple(float(index % 11) / 10 for index in range(spec.numel)), spec.shape)
        for spec in layout
    }
    save_safetensors_sharded_f16(tmp_path, payload, max_shard_bytes=128)

    tensors = load_torch_safetensors_checkpoint(
        str(tmp_path), dimensions, device="cpu", chunk_values=5
    )
    assert set(tensors) == set(payload)
    for spec in layout:
        tensor = tensors[spec.name]
        assert tensor.dtype == torch.float16
        assert tuple(tensor.shape) == spec.shape
        assert tensor.numel() == spec.numel


def test_torch_weight_store_rejects_non_contiguous_chunks():
    pytest.importorskip("torch")
    store = TorchWeightStore(tiny_dimensions())
    spec = sequence_parameter_layout(tiny_dimensions())[0]
    with pytest.raises(ValueError, match="non-contiguous"):
        store.accept_chunk(spec.name, spec.shape, 1, (0.0,))


def test_torch_weight_store_requires_all_parameters_before_finalize():
    pytest.importorskip("torch")
    store = TorchWeightStore(tiny_dimensions())
    with pytest.raises(ValueError, match="incomplete model weights"):
        store.finalize()


@pytest.mark.parametrize("num_heads", [1, 2])
def test_torch_builder_runs_causal_forward_and_backward(num_heads):
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_weight_backend import (
        build_torch_sequence_foundation,
    )

    dimensions = SequenceModelDimensions(
        vocabulary_size=11,
        model_width=4,
        max_sequence_length=6,
        num_layers=2,
        num_heads=num_heads,
        feedforward_width=8,
    )
    generator = torch.Generator().manual_seed(17)
    weights = {
        spec.name: torch.randn(spec.shape, generator=generator, dtype=torch.float32) * 0.03
        for spec in sequence_parameter_layout(dimensions)
    }
    model = build_torch_sequence_foundation(weights, dimensions)
    assert model.parameter("embedding.token.weight").data_ptr() == weights["embedding.token.weight"].data_ptr()
    first = torch.tensor([1, 2, 3], dtype=torch.long)
    changed_future = torch.tensor([1, 2, 9], dtype=torch.long)

    logits_a = model(first)
    logits_b = model(changed_future)
    assert logits_a.shape == (3, dimensions.vocabulary_size)
    assert torch.allclose(logits_a[:2], logits_b[:2], atol=1e-6, rtol=1e-6)

    loss = logits_a.square().mean()
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_torch_training_step_updates_weights_and_reports_metrics():
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_weight_backend import (
        build_torch_sequence_foundation,
        train_torch_sequence_step,
    )

    dimensions = SequenceModelDimensions(
        vocabulary_size=9,
        model_width=4,
        max_sequence_length=5,
        num_layers=1,
        num_heads=2,
        feedforward_width=8,
    )
    generator = torch.Generator().manual_seed(23)
    weights = {
        spec.name: torch.randn(spec.shape, generator=generator, dtype=torch.float32) * 0.02
        for spec in sequence_parameter_layout(dimensions)
    }
    model = build_torch_sequence_foundation(weights, dimensions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.parameter("output.bias").detach().clone()

    metrics = train_torch_sequence_step(
        model, [1, 2, 3], [2, 3, 4], optimizer, max_grad_norm=0.5
    )

    assert metrics["tokens"] == 3
    assert metrics["loss"] > 0
    assert metrics["grad_norm"] > 0
    assert metrics["learning_rate"] == pytest.approx(1e-3)
    assert not torch.equal(before, model.parameter("output.bias").detach())


def test_torch_training_step_rejects_out_of_vocabulary_targets():
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_weight_backend import (
        build_torch_sequence_foundation,
        train_torch_sequence_step,
    )

    dimensions = tiny_dimensions()
    weights = {
        spec.name: torch.zeros(spec.shape, dtype=torch.float32)
        for spec in sequence_parameter_layout(dimensions)
    }
    model = build_torch_sequence_foundation(weights, dimensions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="outside the vocabulary"):
        train_torch_sequence_step(model, [1, 2], [2, 7], optimizer)


def test_torch_builder_uses_fp32_parameters_for_training_and_fp16_for_inference():
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation

    dimensions = tiny_dimensions()
    weights = {
        spec.name: torch.zeros(spec.shape, dtype=torch.float16)
        for spec in sequence_parameter_layout(dimensions)
    }
    train_model = build_torch_sequence_foundation(weights, dimensions, trainable=True)
    infer_model = build_torch_sequence_foundation(weights, dimensions, trainable=False)

    assert train_model.parameter("embedding.token.weight").dtype == torch.float32
    assert infer_model.parameter("embedding.token.weight").dtype == torch.float16
    assert infer_model.parameter("embedding.token.weight").data_ptr() == weights["embedding.token.weight"].data_ptr()
