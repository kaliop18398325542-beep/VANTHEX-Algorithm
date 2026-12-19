import pytest

from vanthex_algorithm.training.model_profile import SequenceModelDimensions
from vanthex_algorithm.training.weight_init import generate_safetensors_model_weights


def test_weight_initializer_writes_valid_deterministic_fp16_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    dimensions = SequenceModelDimensions(
        vocabulary_size=13,
        model_width=8,
        max_sequence_length=7,
        num_layers=2,
        num_heads=2,
        feedforward_width=16,
    )
    first = generate_safetensors_model_weights(
        tmp_path / "first", dimensions, seed=41, max_shard_bytes=1024, chunk_values=7
    )
    second = generate_safetensors_model_weights(
        tmp_path / "second", dimensions, seed=41, max_shard_bytes=1024, chunk_values=7
    )
    assert first["validated"] is True
    assert first["trained"] is False
    assert first["parameter_count"] == second["parameter_count"]
    assert first["weight_bytes"] == second["weight_bytes"]
    assert [
        record["sha256"] for record in first["manifest"]["shards"]
    ] == [
        record["sha256"] for record in second["manifest"]["shards"]
    ]

    from vanthex_algorithm.training.torch_weight_backend import load_torch_safetensors_checkpoint
    weights = load_torch_safetensors_checkpoint(str(tmp_path / "first"), dimensions)
    assert weights["embedding.token.weight"].dtype == torch.float16
    assert torch.all(weights["blocks.0.norm1.gamma"] == 1)
    assert torch.all(weights["blocks.0.norm1.beta"] == 0)
    assert torch.isfinite(weights["output.weight"]).all()
    assert torch.count_nonzero(weights["output.weight"]) > 0


def test_weight_initializer_rejects_invalid_chunk_size(tmp_path):
    pytest.importorskip("torch")
    dimensions = SequenceModelDimensions(8, 4, 4, 1, 2, 8)
    with pytest.raises(ValueError, match="chunk_values"):
        generate_safetensors_model_weights(
            tmp_path / "weights", dimensions, chunk_values=0
        )


def test_numpy_initialization_interoperable(tmp_path):
    np = pytest.importorskip("numpy")
    safe = pytest.importorskip("safetensors")
    dims = SequenceModelDimensions(13, 8, 7, 2, 2, 16)
    kwargs = dict(seed=41, max_shard_bytes=100000, chunk_values=7, backend="numpy")
    first = generate_safetensors_model_weights(tmp_path / "a", dims, **kwargs)
    second = generate_safetensors_model_weights(tmp_path / "b", dims, **kwargs)
    assert first["manifest"] == second["manifest"]
    filename = first["manifest"]["shards"][0]["file"]
    with safe.safe_open(tmp_path / "a" / filename, framework="np") as f:
        assert f.metadata()["trained"] == "false"
        assert np.all(f.get_tensor("blocks.0.norm1.gamma") == 1)
        assert np.all(f.get_tensor("blocks.0.norm1.beta") == 0)
        weight = f.get_tensor("output.weight")
        assert weight.dtype == np.float16 and np.isfinite(weight).all()
        assert np.std(weight) > 0


def test_numpy_chunks_reject_nonfinite_and_wrong_count(tmp_path):
    np = pytest.importorskip("numpy")
    from vanthex_algorithm.training.safetensors_io import F16ArrayChunks, save_safetensors_f16
    for data, shape in [([1e10], (1,)), ([1.0], (2,)), ([1.0, 2.0], (1,))]:
        target = tmp_path / "invalid.safetensors"
        with pytest.raises(ValueError):
            save_safetensors_f16(target, {"x": (F16ArrayChunks([np.asarray(data)]), shape)})
        assert not target.exists()


def test_600mb_profile_exact_layout():
    from vanthex_algorithm.training.profiles import get_model_profile
    from vanthex_algorithm.training.model_profile import sequence_parameter_count
    assert sequence_parameter_count(get_model_profile("600mb")) == 294819840
