import pytest

from vanthex_algorithm.training.memory_estimator import estimate_sequence_memory
from vanthex_algorithm.training.model_profile import SequenceModelDimensions


def dimensions():
    return SequenceModelDimensions(32768, 1280, 4096, 15, 20, 4096)


def test_700mb_profile_memory_estimate_has_explicit_kv_and_adam_costs():
    result = estimate_sequence_memory(dimensions())
    assert result.parameter_count == 346_234_368
    assert result.weight_bytes == 692_468_736
    assert result.kv_cache_bytes == 314_572_800
    assert result.inference_persistent_bytes == 1_007_041_536
    assert result.gradient_bytes == 1_384_937_472
    assert result.optimizer_state_bytes == 2_769_874_944
    assert result.master_weight_bytes == 1_384_937_472
    assert result.training_persistent_bytes == 6_232_218_624
    assert "activations" in result.excluded


def test_kv_cache_scales_with_batch_and_context():
    dims = SequenceModelDimensions(100, 32, 128, 2, 4, 64)
    one = estimate_sequence_memory(dims, batch_size=1, sequence_length=32)
    two = estimate_sequence_memory(dims, batch_size=2, sequence_length=64)
    assert two.kv_cache_bytes == one.kv_cache_bytes * 4


def test_training_state_components_can_be_disabled():
    dims = SequenceModelDimensions(100, 32, 128, 2, 4, 64)
    result = estimate_sequence_memory(
        dims, include_adam_state=False, include_master_weights=False
    )
    assert result.optimizer_state_bytes == 0
    assert result.master_weight_bytes == 0
    assert result.training_persistent_bytes == result.weight_bytes + result.gradient_bytes


@pytest.mark.parametrize("batch", [0, -1, True, 1.5])
def test_invalid_batch_size_rejected(batch):
    with pytest.raises(ValueError, match="batch_size"):
        estimate_sequence_memory(dimensions(), batch_size=batch)


def test_context_cannot_exceed_model_limit():
    with pytest.raises(ValueError, match="sequence_length"):
        estimate_sequence_memory(dimensions(), sequence_length=4097)
