"""Thread-safe circuit breaker state machine."""
from __future__ import annotations

from enum import Enum
import math
import time
from collections.abc import Callable
from threading import Lock


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Consecutive-failure breaker with bounded half-open probes.

    The caller must call record_success/record_failure exactly once for every
    request admitted by allow_request. This primitive does not execute requests.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        reset_timeout: float = 30.0,
        half_open_max_calls: int = 1,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        for name, value in (("failure_threshold", failure_threshold), ("half_open_max_calls", half_open_max_calls)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} 必须为 >= 1 的整数")
        if not math.isfinite(reset_timeout) or reset_timeout <= 0:
            raise ValueError("reset_timeout 必须为有限正数")
        self.failure_threshold = failure_threshold
        self.reset_timeout = float(reset_timeout)
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0
        self._half_open_successes = 0
        self._lock = Lock()

    @property
    def state(self) -> BreakerState:
        with self._lock:
            self._refresh()
            return self._state

    def _refresh(self) -> None:
        if self._state == BreakerState.OPEN:
            assert self._opened_at is not None
            now = float(self._clock())
            if now - self._opened_at >= self.reset_timeout:
                self._state = BreakerState.HALF_OPEN
                self._half_open_in_flight = 0
                self._half_open_successes = 0

    def allow_request(self) -> bool:
        with self._lock:
            self._refresh()
            if self._state == BreakerState.OPEN:
                return False
            if self._state == BreakerState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    return False
                self._half_open_in_flight += 1
            return True

    def record_success(self) -> None:
        with self._lock:
            if self._state == BreakerState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._half_open_successes += 1
                if self._half_open_successes >= self.half_open_max_calls:
                    self._state = BreakerState.CLOSED
                    self._failures = 0
                    self._opened_at = None
            elif self._state == BreakerState.CLOSED:
                self._failures = 0

    def record_failure(self) -> None:
        with self._lock:
            if self._state == BreakerState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._open()
            elif self._state == BreakerState.CLOSED:
                self._failures += 1
                if self._failures >= self.failure_threshold:
                    self._open()

    def _open(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = float(self._clock())
        self._half_open_in_flight = 0
        self._half_open_successes = 0
