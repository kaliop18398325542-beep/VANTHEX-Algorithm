import asyncio
import json
from types import SimpleNamespace
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import pytest

from vanthex_algorithm.training.cache import (
    BatchPagedSequenceKVCacheView, PagedSequenceKVCache, SequenceKVCache,
)
from vanthex_algorithm.training.batch_cache import BatchPagedKVCache
from vanthex_algorithm.training.batch import DecodeBatch
from vanthex_algorithm.training.checkpoint import save_weights
from vanthex_algorithm.training.factory import create_sequence_foundation
from vanthex_algorithm.training.runtime_benchmark import _measure_mode, _percentile
from vanthex_algorithm.training.runtime_cli import _handler_for
from vanthex_algorithm.training.runtime import (
    RuntimeConfig, RuntimeState, VANTHEXRuntime,
)
from vanthex_algorithm.training.sequence import sequence_parameter_registry
from vanthex_algorithm.training.tokenizer import ByteTokenizer


def _trained_weights(path, *, context=8, width=8):
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        model_width=width,
        max_sequence_length=context,
        num_layers=1,
        feedforward_width=16,
        seed=11,
        causal=True,
        num_heads=1,
    )
    save_weights(
        path,
        sequence_parameter_registry(model),
        metadata={
            "model_type": "vanthex-causal-sequence",
            "weights_status": "trained_from_supplied_corpus",
        },
    )


def _config(*, context=8, width=8, **kwargs):
    values = {
        "model_width": width,
        "max_sequence_length": context,
        "num_layers": 1,
        "feedforward_width": 16,
        "num_heads": 1,
        "max_new_tokens": 3,
    }
    values.update(kwargs)
    return RuntimeConfig(**values)


def test_runtime_requires_explicit_permission_for_random_initialization():
    runtime = VANTHEXRuntime(config=_config())
    with pytest.raises(ValueError, match="no trained weights"):
        runtime.start()
    assert runtime.state is RuntimeState.FAILED


def test_runtime_loads_weights_warms_up_generates_and_closes(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    runtime = VANTHEXRuntime(config=_config(), weights_path=weights)

    ready = runtime.start()
    assert ready.state == "ready"
    assert ready.weights_status == "trained_from_supplied_corpus"
    assert runtime.generate("A", max_new_tokens=2)["generated_tokens"] <= 2

    snapshot = runtime.snapshot()
    assert snapshot.requests_total == 1
    assert snapshot.active_requests == 0
    assert snapshot.tokens_generated <= 2
    runtime.close()
    assert runtime.state is RuntimeState.STOPPED
    with pytest.raises(RuntimeError, match="not ready"):
        runtime.generate("A")


def test_runtime_supports_explicit_untrained_smoke_test_mode():
    runtime = VANTHEXRuntime(config=_config(allow_untrained=True))
    snapshot = runtime.start()
    assert snapshot.state == "ready"
    assert snapshot.weights_status == "random_initialization_not_trained"
    runtime.close()


def test_runtime_rejects_weight_architecture_mismatch(tmp_path):
    weights = tmp_path / "wrong-shape.json"
    _trained_weights(weights, context=8, width=8)
    runtime = VANTHEXRuntime(
        config=_config(context=8, width=16),
        weights_path=weights,
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        runtime.start()
    assert runtime.state is RuntimeState.FAILED


def test_async_runtime_api_uses_same_request_path(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    runtime = VANTHEXRuntime(config=_config(), weights_path=weights)
    runtime.start()
    result = asyncio.run(runtime.agenerate("B", max_new_tokens=1))
    assert result["prompt_tokens"] == 2
    assert result["generated_tokens"] <= 1
    assert runtime.snapshot().requests_total == 1
    runtime.close()


def test_continuous_batch_runtime_matches_independent_greedy_generation(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights, context=12, width=8)
    runtime = VANTHEXRuntime(
        config=_config(
            context=12, width=8, max_concurrent_requests=2,
            max_pending_requests=2, max_new_tokens=3,
        ),
        weights_path=weights,
    )
    runtime.start()
    prompts = ["A", "BC", "D"]
    try:
        expected = [
            runtime.generate(prompt, max_new_tokens=3)["token_ids"]
            for prompt in prompts
        ]
        actual = runtime.generate_batch(prompts, max_new_tokens=3)
        assert [item["token_ids"] for item in actual] == expected
        assert [item["prompt_tokens"] for item in actual] == [2, 3, 2]
        assert runtime.snapshot().active_requests == 0
        assert runtime.snapshot().tokens_generated == sum(map(len, expected)) * 2
    finally:
        runtime.close()


def test_continuous_batch_runtime_matches_no_cache_generation(tmp_path):
    weights = tmp_path / "trained-no-cache.json"
    _trained_weights(weights, context=12, width=8)
    runtime = VANTHEXRuntime(
        config=_config(
            context=12, width=8, use_kv_cache=False,
            max_concurrent_requests=2, max_pending_requests=1,
            max_new_tokens=3,
        ),
        weights_path=weights,
    )
    runtime.start()
    prompts = ["A", "BC", "D"]
    try:
        expected = [
            runtime.generate(prompt, max_new_tokens=3)["token_ids"]
            for prompt in prompts
        ]
        actual = runtime.generate_batch(prompts, max_new_tokens=3)
        assert [item["token_ids"] for item in actual] == expected
        assert runtime.snapshot().active_requests == 0
    finally:
        runtime.close()


def test_continuous_batch_runtime_async_api_and_cache_cleanup(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights, context=10, width=8)
    runtime = VANTHEXRuntime(
        config=_config(
            context=10, width=8, max_concurrent_requests=2,
            max_pending_requests=2, max_new_tokens=2,
        ),
        weights_path=weights,
    )
    runtime.start()
    try:
        results = asyncio.run(runtime.agenerate_batch(["E", "F"], max_new_tokens=2))
        assert len(results) == 2
        assert all(item["generated_tokens"] <= 2 for item in results)
        assert runtime.snapshot().active_requests == 0
    finally:
        runtime.close()


def test_continuous_batch_runtime_releases_capacity_after_decode_failure(tmp_path):
    weights = tmp_path / "trained-failure.json"
    _trained_weights(weights, context=12, width=8)
    runtime = VANTHEXRuntime(
        config=_config(
            context=12, width=8, max_concurrent_requests=1,
            max_pending_requests=1, max_new_tokens=3,
        ),
        weights_path=weights,
    )
    runtime.start()
    original_decode = runtime.model.forward_decode_batch

    def fail_decode(*args, **kwargs):
        raise RuntimeError("injected batch decode failure")

    try:
        runtime.model.forward_decode_batch = fail_decode
        with pytest.raises(RuntimeError, match="injected batch decode failure"):
            runtime.generate_batch(["A", "B"], max_new_tokens=3)

        failed = runtime.snapshot()
        assert failed.active_requests == 0
        assert failed.requests_failed == 2

        # Restore inference and prove both queue and execution capacity
        # were returned after the failed batch.
        runtime.model.forward_decode_batch = original_decode
        result = runtime.generate("C", max_new_tokens=1)
        assert result["generated_tokens"] == 1
        assert runtime.snapshot().active_requests == 0
    finally:
        runtime.model.forward_decode_batch = original_decode
        runtime.close()


def test_continuous_batch_runtime_rejects_context_overflow(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights, context=4, width=8)
    runtime = VANTHEXRuntime(
        config=_config(context=4, width=8, max_concurrent_requests=2, max_new_tokens=4),
        weights_path=weights,
    )
    runtime.start()
    try:
        with pytest.raises(ValueError, match="exceed model context"):
            runtime.generate_batch(["ABC"], max_new_tokens=4)
        assert runtime.snapshot().active_requests == 0
    finally:
        runtime.close()


def test_runtime_config_rejects_invalid_capacity():
    with pytest.raises(ValueError, match="max_concurrent_requests"):
        RuntimeConfig(max_concurrent_requests=0)
    with pytest.raises(ValueError, match="divisible"):
        RuntimeConfig(model_width=10, num_heads=4)


@pytest.mark.parametrize("use_cache", [True, False])
def test_streaming_runtime_emits_incremental_events_and_releases_capacity(tmp_path, use_cache):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    runtime = VANTHEXRuntime(
        config=_config(use_kv_cache=use_cache, max_new_tokens=3),
        weights_path=weights,
    )
    runtime.start()

    expected = runtime.generate("C", max_new_tokens=3)["token_ids"]
    events = list(runtime.stream_generate("C", max_new_tokens=3))
    token_events = [event for event in events if event["event"] == "token"]
    done = events[-1]
    assert done["event"] == "done"
    assert done["generated_tokens"] == len(token_events)
    assert [event["token_id"] for event in token_events] == expected
    assert "".join(event["text"] for event in events if event["event"] in ("token", "text_flush")) == runtime.tokenizer.decode(expected)
    assert runtime.snapshot().active_requests == 0
    assert runtime.snapshot().requests_total == 2
    assert all(isinstance(event["text"], str) for event in token_events)
    runtime.close()


def test_streaming_generator_close_releases_request_slots(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    runtime = VANTHEXRuntime(config=_config(max_concurrent_requests=1), weights_path=weights)
    runtime.start()

    stream = runtime.stream_generate("D", max_new_tokens=3)
    next(stream)
    stream.close()
    snapshot = runtime.snapshot()
    assert snapshot.active_requests == 0
    assert snapshot.requests_total == 1
    runtime.close()



def test_http_stream_endpoint_returns_ndjson_events(tmp_path):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    runtime = VANTHEXRuntime(config=_config(), weights_path=weights)
    runtime.start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(
            f"http://127.0.0.1:{server.server_port}/generate/stream",
            data=json.dumps({"prompt": "E", "max_new_tokens": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            assert response.headers.get_content_type() == "application/x-ndjson"
            events = [json.loads(line) for line in response.read().decode("utf-8").splitlines()]
        assert events[-1]["event"] == "done"
        assert sum(event["event"] == "token" for event in events) == events[-1]["generated_tokens"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        runtime.close()



def test_runtime_benchmark_percentiles_are_stable():
    assert _percentile([], 0.95) == 0.0
    assert _percentile([5.0, 1.0, 3.0], 0.50) == 3.0
    assert _percentile([5.0, 1.0, 3.0], 0.95) == 5.0



@pytest.mark.parametrize("use_cache", [True, False])
def test_runtime_benchmark_executes_both_cache_paths(tmp_path, use_cache):
    weights = tmp_path / "trained.json"
    _trained_weights(weights)
    args = SimpleNamespace(
        weights=weights,
        model_width=8,
        max_sequence_length=8,
        layers=1,
        feedforward_width=16,
        num_heads=1,
        max_new_tokens=2,
        max_pending_requests=1,
        prompt="G",
        warmup=0,
        repeats=1,
    )
    result = _measure_mode(args, use_cache)
    assert result["kv_cache"] is use_cache
    assert result["repeats"] == 1
    assert result["request_latency_ms_p95"] >= 0



def test_paged_sequence_cache_matches_contiguous_cached_forward():
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        model_width=8,
        max_sequence_length=8,
        num_layers=2,
        feedforward_width=16,
        seed=23,
        causal=True,
        num_heads=2,
    )
    token_ids = [tokenizer.BOS_ID, tokenizer.BYTE_OFFSET + ord("P"),
                 tokenizer.BYTE_OFFSET + ord("Q")]
    contiguous = SequenceKVCache()
    paged = PagedSequenceKVCache(page_size=2, max_pages=32, max_tokens_per_sequence=8)
    try:
        for token_id in token_ids:
            expected = model.forward_cached(token_id, contiguous)
            actual = model.forward_cached(token_id, paged)
            assert actual.data == pytest.approx(expected.data, rel=1e-10, abs=1e-10)
        assert paged.token_ids == token_ids
        snapshot = paged.snapshot()
        assert snapshot["active_sequences"] == 4
        assert snapshot["stored_tokens"] == len(token_ids) * 4
    finally:
        paged.reset()
    assert paged.snapshot()["active_sequences"] == 0
    assert paged.snapshot()["used_pages"] == 0


def test_paged_sequence_cache_rejects_model_rebinding():
    tokenizer = ByteTokenizer()
    model_a = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE, model_width=8,
        max_sequence_length=4, num_layers=1, feedforward_width=16,
        seed=1, causal=True,
    )
    model_b = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE, model_width=8,
        max_sequence_length=4, num_layers=1, feedforward_width=16,
        seed=2, causal=True,
    )
    cache = PagedSequenceKVCache(page_size=2, max_pages=8)
    model_a.forward_cached(tokenizer.BOS_ID, cache)
    with pytest.raises(ValueError, match="different model"):
        model_b.forward_cached(tokenizer.BOS_ID, cache)
    cache.reset()



def test_shared_batch_cache_views_match_independent_cached_decoding():
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        model_width=8,
        max_sequence_length=8,
        num_layers=2,
        feedforward_width=16,
        seed=37,
        causal=True,
        num_heads=2,
    )
    shared = BatchPagedKVCache(
        page_size=2, max_pages=64, max_active_requests=4,
    )
    view_a = BatchPagedSequenceKVCacheView(shared, "shared-a")
    view_b = BatchPagedSequenceKVCacheView(shared, "shared-b")
    ref_a, ref_b = SequenceKVCache(), SequenceKVCache()
    sequence_a = [tokenizer.BOS_ID, tokenizer.BYTE_OFFSET + ord("A"),
                  tokenizer.BYTE_OFFSET + ord("B")]
    sequence_b = [tokenizer.BOS_ID, tokenizer.BYTE_OFFSET + ord("X")]
    try:
        for token_a, token_b in zip(sequence_a, sequence_b):
            actual_a = model.forward_cached(token_a, view_a)
            expected_a = model.forward_cached(token_a, ref_a)
            actual_b = model.forward_cached(token_b, view_b)
            expected_b = model.forward_cached(token_b, ref_b)
            assert actual_a.data == pytest.approx(expected_a.data, rel=1e-10, abs=1e-10)
            assert actual_b.data == pytest.approx(expected_b.data, rel=1e-10, abs=1e-10)

        # Continue the longer request after the shorter request has stopped.
        actual_a = model.forward_cached(sequence_a[-1], view_a)
        expected_a = model.forward_cached(sequence_a[-1], ref_a)
        assert actual_a.data == pytest.approx(expected_a.data, rel=1e-10, abs=1e-10)
        assert view_a.token_ids == sequence_a
        assert view_b.token_ids == sequence_b
        assert shared.snapshot()["active_requests"] == 2
    finally:
        view_a.reset()
        view_b.reset()
    assert shared.snapshot()["active_requests"] == 0
    assert shared.snapshot()["used_pages"] == 0


def test_shared_batch_cache_view_reset_does_not_release_peer_request():
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE, model_width=8,
        max_sequence_length=8, num_layers=1, feedforward_width=16,
        seed=41, causal=True, num_heads=1,
    )
    shared = BatchPagedKVCache(page_size=2, max_pages=16)
    first = BatchPagedSequenceKVCacheView(shared, "first")
    second = BatchPagedSequenceKVCacheView(shared, "second")
    model.forward_cached(tokenizer.BOS_ID, first)
    model.forward_cached(tokenizer.BOS_ID, second)
    first.reset()
    assert shared.snapshot()["active_requests"] == 1
    assert second.token_ids == [tokenizer.BOS_ID]
    # The released request can be rebound without disturbing the peer.
    model.forward_cached(tokenizer.BOS_ID, first)
    assert first.token_ids == [tokenizer.BOS_ID]
    assert second.token_ids == [tokenizer.BOS_ID]
    first.reset()
    second.reset()



def test_batched_cached_decode_matches_independent_requests_with_ragged_history():
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        model_width=8,
        max_sequence_length=10,
        num_layers=2,
        feedforward_width=16,
        seed=53,
        causal=True,
        num_heads=2,
    )
    histories = {
        "short": [tokenizer.BOS_ID, tokenizer.BYTE_OFFSET + ord("s")],
        "long": [tokenizer.BOS_ID, tokenizer.BYTE_OFFSET + ord("l"),
                 tokenizer.BYTE_OFFSET + ord("o"), tokenizer.BYTE_OFFSET + ord("n")],
    }
    next_tokens = {
        "short": tokenizer.BYTE_OFFSET + ord("!"),
        "long": tokenizer.BYTE_OFFSET + ord("g"),
    }
    batch_caches = {request_id: SequenceKVCache() for request_id in histories}
    reference_caches = {request_id: SequenceKVCache() for request_id in histories}
    try:
        for request_id, history in histories.items():
            for token_id in history:
                model.forward_cached(token_id, batch_caches[request_id])
                model.forward_cached(token_id, reference_caches[request_id])

        batch = DecodeBatch.from_active(
            (request_id, next_tokens[request_id], len(histories[request_id]))
            for request_id in histories
        )
        logits = model.forward_decode_batch(batch, batch_caches)
        assert logits.shape == (2, tokenizer.VOCAB_SIZE)

        for row, request_id in enumerate(batch.request_ids):
            expected = model.forward_cached(
                next_tokens[request_id], reference_caches[request_id]
            )
            actual = logits.data[
                row * tokenizer.VOCAB_SIZE:(row + 1) * tokenizer.VOCAB_SIZE
            ]
            assert actual == pytest.approx(expected.data, rel=1e-9, abs=1e-9)
            assert batch_caches[request_id].token_ids == (
                histories[request_id] + [next_tokens[request_id]]
            )
    finally:
        for cache in batch_caches.values():
            cache.reset()
        for cache in reference_caches.values():
            cache.reset()


def test_batched_cached_decode_rejects_position_history_mismatch():
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE, model_width=8,
        max_sequence_length=6, num_layers=1, feedforward_width=16,
        seed=59, causal=True, num_heads=2,
    )
    cache = SequenceKVCache()
    batch = DecodeBatch.from_active((("bad-position", tokenizer.BOS_ID, 1),))
    with pytest.raises(ValueError, match="position does not match"):
        model.forward_decode_batch(batch, {"bad-position": cache})
    cache.reset()


def test_batched_decode_preflights_all_cache_streams_before_mutating_requests():
    tokenizer = ByteTokenizer()
    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        model_width=8,
        max_sequence_length=8,
        num_layers=1,
        feedforward_width=16,
        seed=59,
        causal=True,
        num_heads=1,
    )
    healthy = SequenceKVCache()
    corrupt = SequenceKVCache()
    model.forward_cached(tokenizer.BOS_ID, healthy)
    model.forward_cached(tokenizer.BOS_ID, corrupt)
    # Simulate a cache whose token history and one KV stream disagree.
    corrupt.keys[0][0].clear()

    batch = DecodeBatch.from_active((
        ("healthy", tokenizer.BYTE_OFFSET + ord("H"), 1),
        ("corrupt", tokenizer.BYTE_OFFSET + ord("C"), 1),
    ))
    before_healthy = tuple(healthy.token_ids)
    before_corrupt = tuple(corrupt.token_ids)
    with pytest.raises(ValueError, match="cache stream length"):
        model.forward_decode_batch(
            batch, {"healthy": healthy, "corrupt": corrupt}
        )

    # The healthy request must not be partially advanced when another
    # request fails preflight validation.
    assert tuple(healthy.token_ids) == before_healthy
    assert tuple(corrupt.token_ids) == before_corrupt
    assert len(healthy.keys[0][0]) == 1


def test_runtime_tiny_temperature_consistency():
    runtime = VANTHEXRuntime(config=_config(allow_untrained=True))
    runtime.start()
    try:
        greedy = runtime.generate("A", max_new_tokens=2)["token_ids"]
        sampled = runtime.generate("A", max_new_tokens=2, temperature=5e-324)["token_ids"]
        batch = runtime.generate_batch(["A"], max_new_tokens=2, temperature=5e-324)
        streamed = [event["token_id"] for event in runtime.stream_generate(
            "A", max_new_tokens=2, temperature=5e-324) if event["event"] == "token"]
        assert greedy == sampled == batch[0]["token_ids"] == streamed
    finally:
        runtime.close()
