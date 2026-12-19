import pytest

from vanthex_algorithm.training.model_profile import SequenceModelDimensions, sequence_parameter_layout


def _model(num_heads=2):
    torch = pytest.importorskip("torch")
    from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation

    dimensions = SequenceModelDimensions(
        vocabulary_size=13,
        model_width=6,
        max_sequence_length=8,
        num_layers=2,
        num_heads=num_heads,
        feedforward_width=10,
    )
    generator = torch.Generator().manual_seed(101 + num_heads)
    weights = {
        spec.name: torch.randn(spec.shape, generator=generator, dtype=torch.float32) * 0.04
        for spec in sequence_parameter_layout(dimensions)
    }
    model = build_torch_sequence_foundation(weights, dimensions)
    return torch, model


@pytest.mark.parametrize("num_heads", [1, 2, 3])
def test_incremental_cached_logits_match_full_causal_forward(num_heads):
    torch, model = _model(num_heads)
    from vanthex_algorithm.training.torch_inference import (
        new_torch_kv_cache,
        torch_forward_cached,
    )

    tokens = [1, 4, 2, 8, 3, 7]
    cache = new_torch_kv_cache(model)
    model.eval()
    with torch.inference_mode():
        for index, token in enumerate(tokens):
            cached_logits = torch_forward_cached(model, token, cache)
            full_logits = model(torch.tensor(tokens[:index + 1], dtype=torch.long))[-1]
            assert torch.allclose(cached_logits, full_logits, atol=2e-5, rtol=2e-5)
            assert cache.sequence_length == index + 1
    cache.reset()
    assert cache.sequence_length == 0


def test_torch_generation_is_greedy_deterministic_and_restores_mode():
    torch, model = _model(2)
    from vanthex_algorithm.training.torch_inference import generate_torch_sequence

    model.train()
    first = generate_torch_sequence(model, [1, 2, 3], max_new_tokens=4)
    second = generate_torch_sequence(model, [1, 2, 3], max_new_tokens=4)
    assert first["token_ids"] == second["token_ids"]
    assert first["prompt_tokens"] == 3
    assert first["generated_tokens"] == len(first["token_ids"])
    assert model.training is True


def test_torch_generation_seeded_sampling_is_reproducible():
    torch, model = _model(2)
    from vanthex_algorithm.training.torch_inference import generate_torch_sequence

    first = generate_torch_sequence(
        model, [1, 2], max_new_tokens=5, temperature=0.8, top_k=5, seed=77
    )
    second = generate_torch_sequence(
        model, [1, 2], max_new_tokens=5, temperature=0.8, top_k=5, seed=77
    )
    assert first["token_ids"] == second["token_ids"]


def test_torch_generation_enforces_context_and_cache_ownership():
    torch, model = _model(2)
    from vanthex_algorithm.training.torch_inference import (
        generate_torch_sequence,
        new_torch_kv_cache,
        torch_forward_cached,
    )

    with pytest.raises(ValueError, match="exceeds model context"):
        generate_torch_sequence(model, [1, 2, 3, 4, 5, 6, 7], max_new_tokens=2)

    other_model = _model(2)[1]
    cache = new_torch_kv_cache(other_model)
    with pytest.raises(ValueError, match="different model"):
        torch_forward_cached(model, 1, cache)


def test_torch_generation_stops_on_eos():
    torch, model = _model(1)
    from vanthex_algorithm.training.torch_inference import generate_torch_sequence

    # Force token 0 to be the deterministic argmax at every position.
    with torch.no_grad():
        model.parameter("output.weight").zero_()
        model.parameter("output.bias").zero_()
        model.parameter("output.bias")[0] = 10
    result = generate_torch_sequence(model, [1], max_new_tokens=5, eos_token_id=0)
    assert result["token_ids"] == [0]



def test_batched_cached_logits_match_independent_request_caches():
    torch, model = _model(2)
    from vanthex_algorithm.training.torch_inference import (
        new_torch_kv_cache,
        torch_forward_cached,
        torch_forward_cached_batch,
    )

    prompts = [[1, 2], [3, 4, 5], [6]]
    batched_caches = [new_torch_kv_cache(model) for _ in prompts]
    reference_caches = [new_torch_kv_cache(model) for _ in prompts]
    model.eval()
    with torch.inference_mode():
        for prompt, batched_cache, reference_cache in zip(
            prompts, batched_caches, reference_caches
        ):
            for token in prompt:
                torch_forward_cached(model, token, batched_cache)
                torch_forward_cached(model, token, reference_cache)

        next_tokens = [7, 8, 9]
        actual = torch_forward_cached_batch(model, next_tokens, batched_caches)
        expected = torch.stack([
            torch_forward_cached(model, token, cache)
            for token, cache in zip(next_tokens, reference_caches)
        ])
        assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5)
        assert [cache.sequence_length for cache in batched_caches] == [3, 4, 2]


def test_batched_generation_matches_independent_greedy_requests():
    torch, model = _model(2)
    from vanthex_algorithm.training.torch_inference import (
        generate_torch_batch,
        generate_torch_sequence,
    )

    prompts = [[1, 2], [3, 4, 5], [6]]
    expected = [
        generate_torch_sequence(model, prompt, max_new_tokens=4)["token_ids"]
        for prompt in prompts
    ]
    actual = generate_torch_batch(model, prompts, max_new_tokens=4)
    assert [item["token_ids"] for item in actual] == expected
    assert [item["prompt_tokens"] for item in actual] == [2, 3, 1]


def test_batched_generation_sampling_is_reproducible_and_caches_are_distinct():
    torch, model = _model(1)
    from vanthex_algorithm.training.torch_inference import generate_torch_batch

    prompts = [[1, 2], [3, 4]]
    first = generate_torch_batch(
        model, prompts, max_new_tokens=3, temperature=0.8, top_k=5, seed=99
    )
    second = generate_torch_batch(
        model, prompts, max_new_tokens=3, temperature=0.8, top_k=5, seed=99
    )
    assert [item["token_ids"] for item in first] == [item["token_ids"] for item in second]


def test_batched_cache_rejects_duplicate_request_cache():
    torch, model = _model(2)
    from vanthex_algorithm.training.torch_inference import (
        new_torch_kv_cache,
        torch_forward_cached_batch,
    )

    cache = new_torch_kv_cache(model)
    with pytest.raises(ValueError, match="distinct"):
        torch_forward_cached_batch(model, [1, 2], [cache, cache])


def test_torch_tiny_temperature_is_stable():
    _, model = _model()
    from vanthex_algorithm.training.torch_inference import generate_torch_sequence
    greedy = generate_torch_sequence(model, [1, 2], max_new_tokens=2)
    sampled = generate_torch_sequence(model, [1, 2], max_new_tokens=2, temperature=5e-324)
    assert greedy["token_ids"] == sampled["token_ids"]
