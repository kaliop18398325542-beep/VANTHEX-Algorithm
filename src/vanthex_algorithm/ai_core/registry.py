"""Explicit registry for discoverable AI algorithm implementations."""

from __future__ import annotations

from threading import RLock

from .contracts import Algorithm


class DuplicateAlgorithmError(ValueError):
    """Raised when an algorithm identifier is already registered."""


class UnknownAlgorithmError(LookupError):
    """Raised when a requested algorithm identifier is not registered."""


class AlgorithmRegistry:
    """Thread-safe in-memory catalog; registration never executes algorithm code."""

    def __init__(self) -> None:
        self._algorithms: dict[str, Algorithm] = {}
        self._lock = RLock()

    def register(self, algorithm: Algorithm) -> None:
        spec = algorithm.spec
        if not spec.algorithm_id.strip():
            raise ValueError("algorithm_id must be non-empty")
        if not callable(getattr(algorithm, "run", None)):
            raise TypeError("algorithm must provide a callable run(request)")
        with self._lock:
            if spec.algorithm_id in self._algorithms:
                raise DuplicateAlgorithmError(spec.algorithm_id)
            self._algorithms[spec.algorithm_id] = algorithm

    def get(self, algorithm_id: str) -> Algorithm:
        with self._lock:
            try:
                return self._algorithms[algorithm_id]
            except KeyError as exc:
                raise UnknownAlgorithmError(algorithm_id) from exc

    def find_by_capability(self, capability: str) -> tuple[Algorithm, ...]:
        if not isinstance(capability, str) or not capability.strip():
            raise ValueError("capability must be a non-empty string")
        with self._lock:
            matches = [
                algorithm
                for algorithm in self._algorithms.values()
                if capability in algorithm.spec.capabilities
            ]
        return tuple(sorted(matches, key=lambda item: item.spec.algorithm_id))

    def list_specs(self) -> tuple:
        with self._lock:
            specs = [algorithm.spec for algorithm in self._algorithms.values()]
        return tuple(sorted(specs, key=lambda spec: spec.algorithm_id))

    def __len__(self) -> int:
        with self._lock:
            return len(self._algorithms)
