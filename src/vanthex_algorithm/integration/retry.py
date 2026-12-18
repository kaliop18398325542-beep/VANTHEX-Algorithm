"""Retry policies and retry budgets.

Retries are opt-in. Callers must only retry operations that are idempotent or
protected by an idempotency key. Delays and clocks are injectable for tests.
"""
from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.1
    max_delay: float = 5.0
    jitter: str = "full"

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("max_attempts 必须是 >= 1 的整数")
        if not math.isfinite(self.base_delay) or not math.isfinite(self.max_delay):
            raise ValueError("延迟参数必须为有限数")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("延迟参数不能为负数")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay 不能小于 base_delay")
        if self.jitter not in {"none", "full", "equal"}:
            raise ValueError("jitter 必须是 none、full 或 equal")

    def delay_for_retry(self, retry_number: int, *, rng: random.Random | None = None) -> float:
        """Return delay for a 1-based retry number, before the next attempt."""
        if isinstance(retry_number, bool) or not isinstance(retry_number, int) or retry_number < 1:
            raise ValueError("retry_number 必须是 >= 1 的整数")
        cap = min(self.max_delay, self.base_delay * (2 ** min(retry_number - 1, 1023)))
        if self.jitter == "none":
            return cap
        generator = rng if rng is not None else random
        if self.jitter == "full":
            return generator.uniform(0.0, cap)
        return cap / 2.0 + generator.uniform(0.0, cap / 2.0)


def run_with_retry(
    operation: Callable[[], T],
    policy: RetryPolicy,
    *,
    retry_if: Callable[[Exception], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Run an operation with bounded retries; re-raise the final exception."""
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if attempt >= policy.max_attempts or (retry_if is not None and not retry_if(exc)):
                raise
            delay = policy.delay_for_retry(attempt, rng=rng)
            if delay:
                sleep(delay)
    raise RuntimeError("unreachable retry state")


class RetryBudget:
    """Thread-safe token budget limiting aggregate retries over time."""

    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(capacity) or not math.isfinite(refill_per_second):
            raise ValueError("budget 参数必须为有限数")
        if capacity <= 0 or refill_per_second < 0:
            raise ValueError("capacity 必须为正数，refill_per_second 不能为负数")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self._tokens = float(capacity)
        self._clock = clock
        self._updated_at = float(clock())
        self._lock = Lock()

    def try_consume(self, amount: float = 1.0) -> bool:
        if not math.isfinite(amount) or amount <= 0 or amount > self.capacity:
            raise ValueError("amount 必须位于 (0, capacity]")
        with self._lock:
            now = float(self._clock())
            if now < self._updated_at:
                raise ValueError("clock 不能倒退")
            elapsed = now - self._updated_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_second)
            self._updated_at = now
            if self._tokens < amount:
                return False
            self._tokens -= amount
            return True

    @property
    def available(self) -> float:
        with self._lock:
            now = float(self._clock())
            if now < self._updated_at:
                raise ValueError("clock 不能倒退")
            self._tokens = min(self.capacity, self._tokens + (now - self._updated_at) * self.refill_per_second)
            self._updated_at = now
            return self._tokens
