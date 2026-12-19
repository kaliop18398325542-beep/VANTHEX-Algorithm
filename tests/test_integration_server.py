import random
import threading

import pytest

from vanthex_algorithm.integration import (
    BreakerState, CircuitBreaker, GCRALimiter, IdempotencyConflict,
    IdempotencyStore, RetryBudget, RetryPolicy, TokenBucket, run_with_retry,
)
from vanthex_algorithm.server import (
    ConsistentHashRing, EWMASelector, LRUCache, PowerOfTwoChoices,
    RoundRobin, SmoothWeightedRoundRobin,
)


class FakeClock:
    def __init__(self, value=0.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def test_retry_policy_and_runner_are_bounded_and_deterministic():
    policy = RetryPolicy(max_attempts=3, base_delay=0.2, max_delay=1.0, jitter="none")
    assert [policy.delay_for_retry(i) for i in (1, 2, 3)] == [0.2, 0.4, 0.8]
    calls, sleeps = [], []
    def operation():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("temporary")
        return "ok"
    assert run_with_retry(operation, policy, sleep=sleeps.append) == "ok"
    assert len(calls) == 3
    assert sleeps == [0.2, 0.4]


def test_retry_policy_validation_and_retry_budget():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    clock = FakeClock()
    budget = RetryBudget(2, 1, clock=clock)
    assert budget.try_consume()
    assert budget.try_consume()
    assert not budget.try_consume()
    clock.advance(0.5)
    assert not budget.try_consume()
    clock.advance(0.5)
    assert budget.try_consume()
    assert not budget.try_consume()


def test_token_bucket_burst_refill_and_retry_after():
    clock = FakeClock()
    bucket = TokenBucket(2, 1, clock=clock)
    assert bucket.allow()
    assert bucket.allow()
    assert not bucket.allow()
    assert bucket.retry_after() == pytest.approx(1)
    clock.advance(1)
    assert bucket.allow()


def test_gcra_burst_spacing_and_retry_after():
    limiter = GCRALimiter(1.0, burst=2, clock=FakeClock())
    assert limiter.allow(now=0)
    assert limiter.allow(now=0)
    assert not limiter.allow(now=0)
    assert limiter.retry_after(now=0) == pytest.approx(1)
    assert limiter.allow(now=1)


def test_circuit_breaker_open_half_open_and_recovery():
    clock = FakeClock()
    breaker = CircuitBreaker(2, 5, 1, clock=clock)
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == BreakerState.OPEN
    assert not breaker.allow_request()
    clock.advance(5)
    assert breaker.allow_request()
    assert breaker.state == BreakerState.HALF_OPEN
    assert not breaker.allow_request()
    breaker.record_success()
    assert breaker.state == BreakerState.CLOSED
    assert breaker.allow_request()


def test_circuit_breaker_half_open_failure_reopens():
    clock = FakeClock()
    breaker = CircuitBreaker(1, 2, 1, clock=clock)
    assert breaker.allow_request()
    breaker.record_failure()
    clock.advance(2)
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == BreakerState.OPEN


def test_idempotency_replays_result_and_rejects_key_reuse():
    store = IdempotencyStore()
    calls = []
    assert store.execute("k", "request-A", lambda: calls.append(1) or 42) == 42
    assert store.execute("k", "request-A", lambda: calls.append(2) or 99) == 42
    assert calls == [1]
    with pytest.raises(IdempotencyConflict):
        store.execute("k", "request-B", lambda: 0)
    assert store.forget("k")
    assert store.execute("k", "request-B", lambda: 7) == 7


def test_idempotency_coalesces_concurrent_duplicate_calls():
    store = IdempotencyStore()
    entered = threading.Event()
    release = threading.Event()
    calls = []
    def operation():
        calls.append(1)
        entered.set()
        assert release.wait(2)
        return "done"
    results = []
    first = threading.Thread(target=lambda: results.append(store.execute("same", "fp", operation)))
    second = threading.Thread(target=lambda: results.append(store.execute("same", "fp", operation)))
    first.start()
    assert entered.wait(2)
    second.start()
    release.set()
    first.join(2)
    second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert results == ["done", "done"]
    assert calls == [1]


def test_round_robin_and_smooth_weighted_round_robin():
    rr = RoundRobin(["a", "b"])
    assert [rr.select() for _ in range(4)] == ["a", "b", "a", "b"]
    weighted = SmoothWeightedRoundRobin({"a": 5, "b": 1})
    picks = [weighted.select() for _ in range(6)]
    assert picks.count("a") == 5
    assert picks.count("b") == 1


def test_power_of_two_choices_selects_lower_load():
    chooser = PowerOfTwoChoices(["a", "b", "c"], rng=random.Random(7))
    for _ in range(20):
        selected = chooser.select({"a": 10, "b": 0, "c": 0})
        assert selected != "a"


def test_ewma_selector_updates_and_validates_latency():
    selector = EWMASelector(["a", "b"], alpha=0.5)
    assert selector.select() == "a"
    selector.record("a", 10)
    selector.record("b", 5)
    assert selector.select() == "b"
    selector.record("a", 2)
    # EWMA(10, 2, alpha=0.5) is 6, still slower than node b at 5.
    assert selector.select() == "b"
    selector.record("a", 0)
    # EWMA becomes 3, so node a now wins.
    assert selector.select() == "a"
    with pytest.raises(ValueError):
        selector.record("a", -1)


def test_consistent_hash_ring_add_remove_and_empty():
    ring = ConsistentHashRing(["a", "b", "c"], virtual_nodes=50)
    before = {key: ring.get(key) for key in (f"key-{i}" for i in range(100))}
    ring.add("d")
    after = {key: ring.get(key) for key in before}
    changed = sum(before[key] != after[key] for key in before)
    assert changed < 60
    assert ring.remove("d")
    assert {key: ring.get(key) for key in before} == before
    assert not ring.remove("missing")
    empty = ConsistentHashRing()
    with pytest.raises(LookupError):
        empty.get("x")


def test_lru_cache_recency_eviction_and_none_values():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", None)
    assert cache.get("a") == 1
    assert cache.get("b", "missing") is None
    # Both gets refresh recency; b was read last and is now most-recently used.
    assert cache.put("c", 3) == ("a", 1)
    assert "a" not in cache
    assert cache.get("b", "missing") is None


def test_invalid_server_algorithm_inputs():
    with pytest.raises(ValueError):
        RoundRobin([])
    with pytest.raises(ValueError):
        SmoothWeightedRoundRobin({"a": 0})
    with pytest.raises(ValueError):
        PowerOfTwoChoices(["a", "a"])
    with pytest.raises(ValueError):
        EWMASelector(["a"], alpha=0)
    with pytest.raises(ValueError):
        ConsistentHashRing(virtual_nodes=0)
    with pytest.raises(ValueError):
        LRUCache(0)


def test_non_finite_configuration_is_rejected():
    with pytest.raises(ValueError):
        RetryPolicy(base_delay=float("nan"))
    with pytest.raises(ValueError):
        RetryBudget(float("inf"), 1)
    with pytest.raises(ValueError):
        RetryBudget(1, float("nan"))
    with pytest.raises(ValueError):
        TokenBucket(float("nan"), 1)
    with pytest.raises(ValueError):
        GCRALimiter(float("inf"))
