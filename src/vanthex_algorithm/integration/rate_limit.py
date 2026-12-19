"""Token Bucket and Generic Cell Rate Algorithm (GCRA) limiters."""
from __future__ import annotations

import math
import time
from threading import Lock
from collections.abc import Callable


class TokenBucket:
    """Allow bursts up to capacity and refill at a constant rate."""

    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(capacity) or capacity <= 0:
            raise ValueError("capacity 必须为有限正数")
        if not math.isfinite(refill_per_second) or refill_per_second < 0:
            raise ValueError("refill_per_second 必须为有限非负数")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self._tokens = float(capacity)
        self._clock = clock
        self._updated_at = float(clock())
        self._lock = Lock()

    def _refill(self, now: float) -> None:
        if not math.isfinite(now) or now < self._updated_at:
            raise ValueError("时间戳必须有限且不能倒退")
        self._tokens = min(self.capacity, self._tokens + (now - self._updated_at) * self.refill_per_second)
        self._updated_at = now

    def allow(self, cost: float = 1.0, *, now: float | None = None) -> bool:
        if not math.isfinite(cost) or cost <= 0 or cost > self.capacity:
            raise ValueError("cost 必须位于 (0, capacity]")
        with self._lock:
            self._refill(float(self._clock() if now is None else now))
            if self._tokens < cost:
                return False
            self._tokens -= cost
            return True

    def retry_after(self, cost: float = 1.0, *, now: float | None = None) -> float:
        if not math.isfinite(cost) or cost <= 0 or cost > self.capacity:
            raise ValueError("cost 必须位于 (0, capacity]")
        with self._lock:
            self._refill(float(self._clock() if now is None else now))
            if self._tokens >= cost:
                return 0.0
            if self.refill_per_second == 0:
                return math.inf
            return (cost - self._tokens) / self.refill_per_second


class GCRALimiter:
    """GCRA rate limiter with a configurable burst allowance.

    interval is the nominal spacing between accepted requests. burst=1 allows
    no burst; burst=N permits N requests at the same instant.
    """

    def __init__(
        self,
        interval: float,
        burst: int = 1,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval 必须为有限正数")
        if isinstance(burst, bool) or not isinstance(burst, int) or burst < 1:
            raise ValueError("burst 必须为 >= 1 的整数")
        self.interval = float(interval)
        self.burst = burst
        self._tolerance = (burst - 1) * self.interval
        self._tat = float(clock())
        self._clock = clock
        self._lock = Lock()

    def allow(self, *, now: float | None = None) -> bool:
        with self._lock:
            current = float(self._clock() if now is None else now)
            if not math.isfinite(current):
                raise ValueError("now 必须为有限数")
            if current < 0:
                raise ValueError("now 不能为负数")
            earliest = self._tat - self._tolerance
            if current < earliest:
                return False
            self._tat = max(self._tat, current) + self.interval
            return True

    def retry_after(self, *, now: float | None = None) -> float:
        with self._lock:
            current = float(self._clock() if now is None else now)
            if not math.isfinite(current):
                raise ValueError("now 必须为有限数")
            return max(0.0, self._tat - self._tolerance - current)
