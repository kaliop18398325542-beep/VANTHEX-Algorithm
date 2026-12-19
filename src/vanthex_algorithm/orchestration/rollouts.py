"""Thread-safe bounded FIFO for versioned rollout records."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Any

@dataclass(frozen=True)
class Rollout:
    payload: Any
    policy_version: int
    prompt_id: str
    def __post_init__(self) -> None:
        if self.policy_version < 0:
            raise ValueError("policy_version must be non-negative")
        if not self.prompt_id:
            raise ValueError("prompt_id must not be empty")

class VersionedRolloutQueue:
    """A bounded local queue; not a distributed worker or persistence system."""
    def __init__(self, *, capacity: int, max_staleness: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if max_staleness < 0:
            raise ValueError("max_staleness must be non-negative")
        self.capacity, self.max_staleness = capacity, max_staleness
        self._items: deque[Rollout] = deque()
        self._lock = Lock()
        self.dropped_stale = 0

    def enqueue(self, rollout: Rollout) -> bool:
        with self._lock:
            if len(self._items) >= self.capacity:
                return False
            self._items.append(rollout)
            return True

    def dequeue(self, *, current_policy_version: int) -> Rollout | None:
        if current_policy_version < 0:
            raise ValueError("current_policy_version must be non-negative")
        with self._lock:
            while self._items:
                item = self._items.popleft()
                age = current_policy_version - item.policy_version
                if age < 0 or age > self.max_staleness:
                    self.dropped_stale += 1
                    continue
                return item
            return None

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
