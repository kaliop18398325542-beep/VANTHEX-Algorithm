import pytest

from vanthex_algorithm.training import (
    ByteTokenizer, Embedding, LayerNorm, Linear, SequenceFoundation,
    SelfAttention, TokenEmbedding, TransformerBlock, Tensor,
    Adam, WarmupCosineScheduler, SequenceDataset, SequenceSampler, autoregressive_generate,
    evaluate_sequence, load_sequence_checkpoint, save_sequence_checkpoint,
    sequence_parameter_registry, train_sequence_epoch,
)


def _linear(rows, cols, *, identity=False):
    values = [
        [1.0 if identity and i == j else 0.01 for j in range(cols)]
        for i in range(rows)
    ]
    return Linear(
        Tensor.from_data(values, requires_grad=True),
        Tensor.from_data([0.0] * cols, requires_grad=True),
    )


def _tiny_model(*, causal):
    width, vocab, context = 2, ByteTokenizer.VOCAB_SIZE, 8
    embedding = TokenEmbedding(
        Embedding(Tensor.from_data([[0.02 * (i + j + 1) for j in range(width)]
                                    for i in range(vocab)], requires_grad=True)),
        Embedding(Tensor.from_data([[0.01 * (i + j + 1) for j in range(width)]
                                    for i in range(context)], requires_grad=True)),
    )
    norm1 = LayerNorm(Tensor.from_data([1.0, 1.0], requires_grad=True),
                      Tensor.from_data([0.0, 0.0], requires_grad=True))
    norm2 = LayerNorm(Tensor.from_data([1.0, 1.0], requires_grad=True),
                      Tensor.from_data([0.0, 0.0], requires_grad=True))
    attention = SelfAttention(
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
    )
    block = TransformerBlock(
        norm1, attention, norm2,
        _linear(width, width, identity=True),
        _linear(width, width, identity=True),
    )
    output_weight = Tensor.from_data(
        [[0.001 * (i + j + 1) for j in range(vocab)] for i in range(width)],
        requires_grad=True,
    )
    output_bias = Tensor.from_data([0.0] * vocab, requires_grad=True)
    return SequenceFoundation(
        embedding, (block,), output_weight, output_bias, causal=causal
    )


def test_sequence_foundation_causal_mode_and_greedy_generation():
    model = _tiny_model(causal=True)
    generated = autoregressive_generate(
        model, [1, 3, 4], max_new_tokens=3, temperature=0.0
    )
    assert len(generated) == 6
    assert generated[:3] == [1, 3, 4]


def test_generation_rejects_bidirectional_model():
    model = _tiny_model(causal=False)
    try:
        autoregressive_generate(model, [1], max_new_tokens=1)
    except ValueError as error:
        assert "causal=True" in str(error)
    else:
        raise AssertionError("bidirectional model must not be used for generation")


def test_sampling_is_reproducible_with_seed():
    model = _tiny_model(causal=True)
    kwargs = dict(max_new_tokens=4, temperature=0.8, top_k=5, seed=17)
    assert autoregressive_generate(model, [1, 3], **kwargs) == (
        autoregressive_generate(model, [1, 3], **kwargs)
    )


def test_end_to_end_causal_training_updates_weights_and_resumes(tmp_path):
    model = _tiny_model(causal=True)
    dataset = SequenceDataset.from_text("abcabc", sequence_length=2)
    sampler = SequenceSampler(len(dataset), seed=9, shuffle=True)
    registry = sequence_parameter_registry(model)
    optimizer = Adam(learning_rate=0.0005)
    scheduler = WarmupCosineScheduler(
        total_steps=len(dataset), peak_lr=0.0005, minimum_lr=0.0001
    )
    before = evaluate_sequence(model, dataset)["loss"]
    before_weights = registry.state_dict()

    metrics = train_sequence_epoch(model, dataset, sampler, optimizer, scheduler=scheduler)
    after = evaluate_sequence(model, dataset)["loss"]
    assert metrics["samples"] == len(dataset)
    assert sampler.epoch == 1
    assert sampler.cursor == 0
    assert scheduler.step_count == len(dataset)
    assert optimizer.learning_rate == scheduler.last_lr
    assert registry.state_dict() != before_weights
    assert after >= 0.0 and before >= 0.0

    checkpoint = tmp_path / "causal-model.vhxstate.json"
    save_sequence_checkpoint(
        checkpoint, registry, optimizer, sampler,
        global_step=metrics["samples"], scheduler=scheduler,
    )
    restored_model = _tiny_model(causal=True)
    restored_registry = sequence_parameter_registry(restored_model)
    restored_sampler = SequenceSampler(len(dataset))
    restored_optimizer = Adam(learning_rate=0.0005)
    restored_scheduler = WarmupCosineScheduler(
        total_steps=len(dataset), peak_lr=0.0005, minimum_lr=0.0001
    )
    state = load_sequence_checkpoint(
        checkpoint, restored_registry, restored_optimizer, restored_sampler,
        scheduler=restored_scheduler,
    )
    assert state["epoch"] == 1
    assert restored_registry.state_dict() == registry.state_dict()
    assert restored_sampler.state_dict() == sampler.state_dict()
    assert restored_scheduler.state_dict() == scheduler.state_dict()


def test_sequence_model_factory_is_seed_reproducible():
    from vanthex_algorithm.training import create_sequence_foundation

    first = create_sequence_foundation(
        vocabulary_size=ByteTokenizer.VOCAB_SIZE,
        model_width=4, max_sequence_length=8,
        num_layers=1, feedforward_width=8, seed=31,
    )
    second = create_sequence_foundation(
        vocabulary_size=ByteTokenizer.VOCAB_SIZE,
        model_width=4, max_sequence_length=8,
        num_layers=1, feedforward_width=8, seed=31,
    )
    third = create_sequence_foundation(
        vocabulary_size=ByteTokenizer.VOCAB_SIZE,
        model_width=4, max_sequence_length=8,
        num_layers=1, feedforward_width=8, seed=32,
    )
    assert first.causal is True
    assert [p.data for p in first.parameters] == [p.data for p in second.parameters]
    assert [p.data for p in first.parameters] != [p.data for p in third.parameters]



def test_kv_cache_logits_match_full_sequence_single_head_and_multi_head():
    from vanthex_algorithm.training import SequenceKVCache, create_sequence_foundation

    for num_heads in (1, 2):
        model = create_sequence_foundation(
            vocabulary_size=20, model_width=4, max_sequence_length=8,
            num_layers=2, feedforward_width=8, seed=41, num_heads=num_heads,
            causal=True,
        )
        cache = SequenceKVCache()
        tokens = [1, 3, 7, 2, 9]
        for index, token in enumerate(tokens):
            cached_logits = model.forward_cached(token, cache)
            full_logits = model(tokens[:index + 1])
            assert cached_logits.data == pytest.approx(full_logits.data[-model.vocabulary_size:], abs=1e-9)
        assert cache.token_ids == tokens


def test_cached_and_uncached_generation_match_with_sampling_and_context_rollover():
    from vanthex_algorithm.training import create_sequence_foundation

    model = create_sequence_foundation(
        vocabulary_size=13, model_width=4, max_sequence_length=4,
        num_layers=2, feedforward_width=8, seed=53, num_heads=2, causal=True,
    )
    kwargs = dict(max_new_tokens=9, temperature=0.7, top_k=5, seed=91)
    cached = autoregressive_generate(model, [1, 2, 3], use_cache=True, **kwargs)
    uncached = autoregressive_generate(model, [1, 2, 3], use_cache=False, **kwargs)
    assert cached == uncached


def test_kv_cache_rejects_other_model_and_full_context():
    from vanthex_algorithm.training import SequenceKVCache, create_sequence_foundation
    import pytest

    first = create_sequence_foundation(
        vocabulary_size=10, model_width=4, max_sequence_length=2,
        num_layers=1, feedforward_width=8, seed=1,
    )
    second = create_sequence_foundation(
        vocabulary_size=10, model_width=4, max_sequence_length=2,
        num_layers=1, feedforward_width=8, seed=1,
    )
    cache = SequenceKVCache()
    first.forward_cached(1, cache)
    with pytest.raises(ValueError, match="different model"):
        second.forward_cached(2, cache)
    first.forward_cached(2, cache)
    with pytest.raises(ValueError, match="full"):
        first.forward_cached(3, cache)


def test_sampling_at_subnormal_temperature_matches_greedy():
    model = _tiny_model(causal=True)
    assert autoregressive_generate(model, [1, 3], temperature=5e-324, max_new_tokens=2) == (
        autoregressive_generate(model, [1, 3], temperature=0, max_new_tokens=2)
    )
