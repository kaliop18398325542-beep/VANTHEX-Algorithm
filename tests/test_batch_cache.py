from types import SimpleNamespace

import pytest

from vanthex_algorithm.training.batch_cache import BatchPagedKVCache


def _model(layers=1, heads=2):
    attention = SimpleNamespace(heads=tuple(object() for _ in range(heads)))
    return SimpleNamespace(blocks=tuple(SimpleNamespace(attention=attention)
                                        for _ in range(layers)))


def test_batch_paged_cache_shares_global_pool_and_isolates_requests():
    cache = BatchPagedKVCache(page_size=2, max_pages=4, max_active_requests=2)
    model = _model()
    cache.bind("request-a", model)
    cache.bind("request-b", model)
    cache.append("request-a", 0, 0, (1.0,), (10.0,))
    cache.append("request-b", 0, 0, (2.0,), (20.0,))
    cache.append("request-a", 0, 1, (3.0,), (30.0,))
    assert cache.read("request-a", 0, 0) == (((1.0,), (10.0,)),)
    assert cache.read("request-b", 0, 0) == (((2.0,), (20.0,)),)
    assert cache.snapshot()["active_requests"] == 2


def test_batch_paged_cache_releases_only_selected_request_pages():
    cache = BatchPagedKVCache(page_size=1, max_pages=3)
    model = _model(heads=1)
    cache.bind("a", model)
    cache.bind("b", model)
    cache.append("a", 0, 0, (1,), (1,))
    cache.append("b", 0, 0, (2,), (2,))
    assert cache.release("a") == 1
    assert cache.read("b", 0, 0) == (((2,), (2,)),)
    assert cache.snapshot()["used_pages"] == 1


def test_batch_paged_cache_enforces_global_capacity_and_request_limit():
    cache = BatchPagedKVCache(page_size=1, max_pages=1, max_active_requests=1)
    model = _model(heads=1)
    cache.bind("a", model)
    with pytest.raises(OverflowError, match="active KV"):
        cache.bind("b", model)
    cache.append("a", 0, 0, (1,), (1,))
    with pytest.raises(MemoryError, match="no free pages"):
        cache.append("a", 0, 0, (2,), (2,))
    assert cache.sequence_length("a", 0, 0) == 1


def test_batch_paged_cache_tracks_token_history_and_validates_model_identity():
    cache = BatchPagedKVCache()
    model = _model()
    cache.bind("a", model)
    cache.append_token("a", 7)
    cache.append_token("a", 8)
    assert cache.token_ids("a") == (7, 8)
    with pytest.raises(ValueError, match="different model"):
        cache.bind("a", _model())
    with pytest.raises(ValueError):
        cache.append_token("a", -1)
