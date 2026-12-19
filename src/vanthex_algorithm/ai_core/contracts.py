"""Typed, model-agnostic contracts shared by AI algorithm subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True)
class AlgorithmSpec:
    """Stable metadata describing an algorithm implementation."""

    algorithm_id: str
    name: str
    version: str
    domain: str
    capabilities: tuple[str, ...] = ()
    deterministic: bool = True

    def __post_init__(self) -> None:
        for label, value in (
            ("algorithm_id", self.algorithm_id),
            ("name", self.name),
            ("version", self.version),
            ("domain", self.domain),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a non-empty string")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("capabilities must not contain duplicates")
        if any(not item.strip() for item in self.capabilities):
            raise ValueError("capabilities must be non-empty strings")


@dataclass(frozen=True)
class AlgorithmInput:
    """One task-scoped invocation; payload interpretation belongs to the algorithm."""

    payload: Any
    task_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")


@dataclass(frozen=True)
class AlgorithmOutput:
    """Algorithm result and machine-readable diagnostics."""

    payload: Any
    algorithm_id: str
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Algorithm(Protocol):
    """Bounded algorithm interface; implementations must not hide external side effects."""

    @property
    def spec(self) -> AlgorithmSpec:
        ...

    def run(self, request: AlgorithmInput) -> AlgorithmOutput:
        ...
