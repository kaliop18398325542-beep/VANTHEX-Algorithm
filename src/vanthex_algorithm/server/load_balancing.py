"""Deterministic and adaptive load-balancing primitives."""
from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Mapping, Sequence
from threading import Lock
from typing import TypeVar

T = TypeVar("T")


class RoundRobin:
    def __init__(self, nodes: Sequence[T]) -> None:
        if not nodes:
            raise ValueError("nodes 不能为空")
        self._nodes = tuple(nodes)
        self._index = 0
        self._lock = Lock()

    def select(self) -> T:
        with self._lock:
            node = self._nodes[self._index]
            self._index = (self._index + 1) % len(self._nodes)
            return node


class SmoothWeightedRoundRobin:
    """Smooth weighted round robin with O(n) selection and O(n) state."""

    def __init__(self, weights: Mapping[T, int]) -> None:
        if not weights:
            raise ValueError("weights 不能为空")
        if any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in weights.values()):
            raise ValueError("权重必须为正整数")
        self._weights = dict(weights)
        self._current = {node: 0 for node in weights}
        self._total = sum(weights.values())
        self._lock = Lock()

    def select(self) -> T:
        with self._lock:
            for node, weight in self._weights.items():
                self._current[node] += weight
            chosen = max(self._weights, key=lambda node: self._current[node])
            self._current[chosen] -= self._total
            return chosen


class PowerOfTwoChoices:
    """Pick the less-loaded of two random distinct nodes."""

    def __init__(self, nodes: Sequence[T], *, rng: random.Random | None = None) -> None:
        if not nodes:
            raise ValueError("nodes 不能为空")
        if len(set(nodes)) != len(nodes):
            raise ValueError("nodes 必须唯一")
        self._nodes = tuple(nodes)
        self._rng = rng if rng is not None else random.Random()
        self._lock = Lock()

    def select(self, loads: Mapping[T, float]) -> T:
        if any(node not in loads for node in self._nodes):
            raise ValueError("loads 必须包含所有节点")
        if any(not math.isfinite(float(loads[node])) or float(loads[node]) < 0 for node in self._nodes):
            raise ValueError("节点负载必须为有限非负数")
        if len(self._nodes) == 1:
            return self._nodes[0]
        with self._lock:
            a, b = self._rng.sample(self._nodes, 2)
        return a if loads[a] <= loads[b] else b


class EWMASelector:
    """Select the node with the lowest observed EWMA latency."""

    def __init__(self, nodes: Sequence[T], *, alpha: float = 0.2) -> None:
        if not nodes or len(set(nodes)) != len(nodes):
            raise ValueError("nodes 必须非空且唯一")
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha 必须位于 (0, 1]")
        self._latency = {node: None for node in nodes}
        self._alpha = float(alpha)
        self._lock = Lock()

    def record(self, node: T, latency: float) -> None:
        value = float(latency)
        if node not in self._latency:
            raise KeyError(node)
        if not math.isfinite(value) or value < 0:
            raise ValueError("latency 必须为有限非负数")
        with self._lock:
            old = self._latency[node]
            self._latency[node] = value if old is None else self._alpha * value + (1 - self._alpha) * old

    def select(self) -> T:
        with self._lock:
            return min(
                self._latency,
                key=lambda node: (
                    math.inf if self._latency[node] is None else self._latency[node],
                    repr(node),
                ),
            )


class ConsistentHashRing:
    """Consistent-hash ring using SHA-256 and configurable virtual nodes."""

    def __init__(
        self,
        nodes: Sequence[str] = (),
        *,
        virtual_nodes: int = 100,
        hash_fn: Callable[[bytes], int] | None = None,
    ) -> None:
        if isinstance(virtual_nodes, bool) or not isinstance(virtual_nodes, int) or virtual_nodes < 1:
            raise ValueError("virtual_nodes 必须为正整数")
        self.virtual_nodes = virtual_nodes
        self._hash_fn = hash_fn or (lambda data: int.from_bytes(hashlib.sha256(data).digest(), "big"))
        self._ring: list[tuple[int, str]] = []
        self._nodes: set[str] = set()
        self._lock = Lock()
        for node in nodes:
            self.add(node)

    def add(self, node: str) -> None:
        if not isinstance(node, str) or not node:
            raise ValueError("node 必须为非空字符串")
        with self._lock:
            if node in self._nodes:
                return
            points = [
                (self._hash_fn(f"{node}#{i}".encode("utf-8")), node)
                for i in range(self.virtual_nodes)
            ]
            self._ring.extend(points)
            self._ring.sort(key=lambda item: item[0])
            self._nodes.add(node)

    def remove(self, node: str) -> bool:
        with self._lock:
            if node not in self._nodes:
                return False
            self._ring = [point for point in self._ring if point[1] != node]
            self._nodes.remove(node)
            return True

    def get(self, key: str) -> str:
        if not isinstance(key, str):
            raise TypeError("key 必须为字符串")
        with self._lock:
            if not self._ring:
                raise LookupError("哈希环没有节点")
            point = self._hash_fn(key.encode("utf-8"))
            low, high = 0, len(self._ring)
            while low < high:
                middle = (low + high) // 2
                if self._ring[middle][0] < point:
                    low = middle + 1
                else:
                    high = middle
            return self._ring[low % len(self._ring)][1]
