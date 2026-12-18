"""In-memory idempotency primitive for protecting retried operations."""
from __future__ import annotations

from collections.abc import Callable
from threading import Condition
from typing import TypeVar

T = TypeVar("T")


class IdempotencyConflict(ValueError):
    """Raised when one idempotency key is reused for a different request."""


class IdempotencyStore:
    """Coalesce concurrent duplicate operations and replay completed results.

    This implementation is process-local and volatile. It is not a substitute
    for a durable database uniqueness constraint in multi-process deployments.
    """

    def __init__(self) -> None:
        self._condition = Condition()
        self._entries: dict[str, tuple[str, bool, object]] = {}

    def execute(self, key: str, fingerprint: str, operation: Callable[[], T]) -> T:
        if not isinstance(key, str) or not key:
            raise ValueError("key 必须为非空字符串")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("fingerprint 必须为非空字符串")
        while True:
            with self._condition:
                entry = self._entries.get(key)
                if entry is None:
                    self._entries[key] = (fingerprint, False, None)
                    owner = True
                else:
                    existing_fingerprint, completed, result = entry
                    if existing_fingerprint != fingerprint:
                        raise IdempotencyConflict("同一个幂等键不能对应不同请求")
                    if completed:
                        return result  # type: ignore[return-value]
                    self._condition.wait()
                    owner = False
            if owner:
                break

        try:
            result = operation()
        except BaseException:
            with self._condition:
                current = self._entries.get(key)
                if current is not None and current[0] == fingerprint and not current[1]:
                    del self._entries[key]
                self._condition.notify_all()
            raise

        with self._condition:
            self._entries[key] = (fingerprint, True, result)
            self._condition.notify_all()
        return result  # type: ignore[return-value]

    def forget(self, key: str) -> bool:
        """Forget a completed key; pending operations cannot be forgotten."""
        with self._condition:
            entry = self._entries.get(key)
            if entry is None or not entry[1]:
                return False
            del self._entries[key]
            return True
