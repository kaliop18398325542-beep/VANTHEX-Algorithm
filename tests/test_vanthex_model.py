import pytest

from vanthex_algorithm.training.model_profile import (
    SequenceModelDimensions,
    sequence_parameter_layout,
)
from vanthex_algorithm.training.vanthex_model import (
    VanthexModel,
    VanthexModelConfig,
)


class FakeTokenizer:
    def __init__(self, vocabulary_size):
        self.vocabulary_size = vocabulary_size


def test_vanthex_model_rejects_tokenizer_vocabulary_mismatch(tmp_path):
    dimensions = SequenceModelDimensions(32, 8, 16, 1, 2, 16)
    config = VanthexModelConfig(tmp_path / "weights", tmp_path / "tokenizer", dimensions=dimensions)

    with pytest.raises(ValueError, match="tokenizer vocabulary"):
        VanthexModel(config, object(), FakeTokenizer(31))


def test_vanthex_model_accepts_matching_tokenizer_vocabulary(tmp_path):
    dimensions = SequenceModelDimensions(32, 8, 16, 1, 2, 16)
    config = VanthexModelConfig(tmp_path / "weights", tmp_path / "tokenizer", dimensions=dimensions)
    instance = VanthexModel(config, object(), FakeTokenizer(32))

    assert instance.config.dimensions == dimensions


def test_torch_model_forward_matches_incremental_kv_cache():
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_inference import (
        new_torch_kv_cache,
        torch_forward_cached,
    )
    from vanthex_algorithm.training.torch_weight_backend import (
        build_torch_sequence_foundation,
    )

    dimensions = SequenceModelDimensions(32, 8, 16, 1, 2, 16)
    torch.manual_seed(7)
    weights = {
        spec.name: torch.randn(spec.shape, dtype=torch.float32) * 0.02
        for spec in sequence_parameter_layout(dimensions)
    }
    model = build_torch_sequence_foundation(weights, dimensions, trainable=False)
    tokens = torch.tensor([[1, 4, 7, 2]], dtype=torch.long)

    model.eval()
    with torch.inference_mode():
        full_logits = model(tokens)
        cache = new_torch_kv_cache(model)
        cached_logits = None
        for token_id in tokens[0].tolist():
            cached_logits = torch_forward_cached(model, token_id, cache)

    assert cached_logits is not None
    torch.testing.assert_close(cached_logits, full_logits[0, -1], rtol=1e-5, atol=1e-6)
