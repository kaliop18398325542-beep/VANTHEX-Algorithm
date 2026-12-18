import pytest

from vanthex_algorithm.training.paged_cache import PagedKVCache


def test_paged_cache_crosses_page_boundaries_and_reads_in_order():
    cache = PagedKVCache(page_size=2, max_pages=4)
    cache.allocate_sequence("a")
    assert [cache.append("a", (i, "k"), (i, "v")) for i in range(5)] == list(range(5))
    assert cache.read_all("a") == tuple(((i, "k"), (i, "v")) for i in range(5))
    assert cache.snapshot()["used_pages"] == 3


def test_paged_cache_isolates_sequences_and_reuses_released_pages():
    cache = PagedKVCache(page_size=2, max_pages=2)
    cache.allocate_sequence("a")
    cache.allocate_sequence("b")
    cache.append("a", "a-key", "a-value")
    cache.append("b", "b-key", "b-value")
    assert cache.read("a", 0) == ("a-key", "a-value")
    assert cache.read("b", 0) == ("b-key", "b-value")
    assert cache.release("a") == 1
    cache.allocate_sequence("c")
    cache.append("c", "c-key", "c-value")
    assert cache.read("b", 0) == ("b-key", "b-value")
    assert cache.read("c", 0) == ("c-key", "c-value")


def test_paged_cache_exhaustion_is_explicit_and_does_not_corrupt_state():
    cache = PagedKVCache(page_size=1, max_pages=1)
    cache.allocate_sequence("a")
    cache.allocate_sequence("b")
    cache.append("a", 1, 1)
    with pytest.raises(MemoryError, match="no free pages"):
        cache.append("b", 2, 2)
    assert cache.read("a", 0) == (1, 1)
    assert cache.sequence_length("b") == 0


def test_paged_cache_release_reclaims_partial_and_full_pages():
    cache = PagedKVCache(page_size=4, max_pages=3)
    cache.allocate_sequence("a")
    for i in range(5):
        cache.append("a", i, -i)
    assert cache.release("a") == 2
    assert cache.snapshot()["used_pages"] == 0
    assert cache.snapshot()["free_pages"] == 3


def test_paged_cache_validates_limits_and_sequence_lifecycle():
    with pytest.raises(ValueError):
        PagedKVCache(page_size=0)
    cache = PagedKVCache(page_size=2, max_pages=1, max_tokens_per_sequence=1)
    with pytest.raises(KeyError):
        cache.append("missing", 1, 1)
    cache.allocate_sequence("a")
    with pytest.raises(ValueError, match="already exists"):
        cache.allocate_sequence("a")
    cache.append("a", 1, 1)
    with pytest.raises(OverflowError):
        cache.append("a", 2, 2)
    with pytest.raises(IndexError):
        cache.read("a", 1)
    assert cache.release("a") == 1
