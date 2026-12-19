"""Bounded in-memory cache policies."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Iterator
from threading import RLock
from typing import Generic, TypeVar, cast

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")
_MISSING = object()


class LRUCache(Generic[K, V]):
    """Least-recently-used cache with O(1) get/put/evict operations."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity 必须为正整数")
        self.capacity = capacity
        self._items: OrderedDict[K, V] = OrderedDict()
        self._lock = RLock()

    def get(self, key: K, default: object = None) -> V | object:
        with self._lock:
            value = self._items.get(key, _MISSING)
            if value is _MISSING:
                return default
            self._items.move_to_end(key)
            return cast(V, value)

    def put(self, key: K, value: V) -> tuple[K, V] | None:
        with self._lock:
            evicted = None
            if key in self._items:
                self._items.move_to_end(key)
            self._items[key] = value
            if len(self._items) > self.capacity:
                evicted = self._items.popitem(last=False)
            return evicted

    def pop(self, key: K, default: object = None) -> V | object:
        with self._lock:
            return self._items.pop(key, default)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._items

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def items(self) -> Iterator[tuple[K, V]]:
        with self._lock:
            snapshot = tuple(self._items.items())
        return iter(snapshot)
