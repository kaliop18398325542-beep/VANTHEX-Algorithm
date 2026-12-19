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
