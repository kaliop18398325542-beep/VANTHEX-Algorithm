"""Unified orchestration core for VANTHEX algorithm families."""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping
from .fusion import FusionResult, MultiDomainFusion, Signal

AlgorithmHandler = Callable[[Mapping[str, Any]], Any]

@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    domain: str
    handler: AlgorithmHandler
    produces: str
    consumes: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    required: bool = False

    def __post_init__(self):
        if not self.name or not self.domain or not self.produces:
            raise ValueError("algorithm name, domain and output key must be non-empty")
        if not callable(self.handler):
            raise ValueError("algorithm handler must be callable")
        if len(set(self.consumes)) != len(self.consumes) or len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("consumes and dependencies must be unique")
        if self.name in self.depends_on:
            raise ValueError("an algorithm cannot depend on itself")

@dataclass(frozen=True)
class AlgorithmExecution:
    name: str
    domain: str
    status: str
    output_key: str
    error: str | None = None

@dataclass(frozen=True)
class EngineReport:
    outputs: Mapping[str, Any]
    executions: tuple[AlgorithmExecution, ...]
    fusion: tuple[FusionResult, ...] = ()

    @property
    def succeeded(self) -> bool:
        return all(x.status == "success" for x in self.executions)

    @property
    def failed(self) -> tuple[AlgorithmExecution, ...]:
        return tuple(x for x in self.executions if x.status == "failed")

class VANTHEXEngine:
    """Deterministic DAG executor with optional confidence-aware decision fusion.

    Each registered stage retains its own algorithm. A run executes requested
    stages and dependencies in topological order. Handlers receive a read-only
    snapshot of initial inputs and successful stage outputs. Failures isolate
    dependent stages; independent stages continue unless fail-fast is enabled
    or the failing stage is marked required. Nothing runs at import time.
    """
    def __init__(self, fusion: MultiDomainFusion | None = None, *, stop_on_error: bool = False):
        self._algorithms: dict[str, AlgorithmSpec] = {}
        self._fusion = fusion
        self._stop_on_error = bool(stop_on_error)

    @property
    def algorithms(self) -> tuple[AlgorithmSpec, ...]:
        return tuple(self._algorithms[k] for k in sorted(self._algorithms))

    def register(self, spec: AlgorithmSpec) -> None:
        if spec.name in self._algorithms:
            raise ValueError(f"algorithm already registered: {spec.name}")
        if any(x.produces == spec.produces for x in self._algorithms.values()):
            raise ValueError(f"output key already registered: {spec.produces}")
        missing = set(spec.depends_on) - set(self._algorithms)
        if missing:
            raise ValueError(f"dependencies must be registered first: {sorted(missing)}")
        self._algorithms[spec.name] = spec

    def _plan(self, selected: Iterable[str] | None) -> tuple[str, ...]:
        requested = set(self._algorithms if selected is None else selected)
        unknown = requested - set(self._algorithms)
        if unknown:
            raise KeyError(f"unknown algorithms: {sorted(unknown)}")
        needed: set[str] = set()
        def include(name: str) -> None:
            if name in needed:
                return
            needed.add(name)
            for dep in self._algorithms[name].depends_on:
                include(dep)
        for name in requested:
            include(name)
        ordered: list[str] = []
        temporary: set[str] = set()
        permanent: set[str] = set()
        def visit(name: str) -> None:
            if name in permanent:
                return
            if name in temporary:
                raise ValueError("algorithm dependency cycle detected")
            temporary.add(name)
            for dep in sorted(self._algorithms[name].depends_on):
                visit(dep)
            temporary.remove(name)
            permanent.add(name)
            ordered.append(name)
        for name in sorted(needed):
            visit(name)
        return tuple(ordered)

    def run(self, inputs: Mapping[str, Any], *, algorithms: Iterable[str] | None = None,
            signals: Iterable[Signal] = (), minimum_coverage: float = 0.0) -> EngineReport:
        if not isinstance(inputs, Mapping):
            raise TypeError("inputs must be a mapping")
        if not 0.0 <= minimum_coverage <= 1.0:
            raise ValueError("minimum_coverage must be in [0, 1]")
        plan = self._plan(algorithms)
        outputs: dict[str, Any] = dict(inputs)
        executions: list[AlgorithmExecution] = []
        failed: set[str] = set()
        halted = False
        for name in plan:
            spec = self._algorithms[name]
            if halted or any(dep in failed for dep in spec.depends_on):
                executions.append(AlgorithmExecution(name, spec.domain, "skipped", spec.produces, "dependency failed or execution halted"))
                failed.add(name)
                continue
            missing = [key for key in spec.consumes if key not in outputs]
            if missing:
                message = f"missing required inputs: {missing}"
                executions.append(AlgorithmExecution(name, spec.domain, "failed", spec.produces, message))
                failed.add(name)
                if self._stop_on_error or spec.required:
                    halted = True
                continue
            try:
                value = spec.handler(MappingProxyType(dict(outputs)))
                outputs[spec.produces] = value
                executions.append(AlgorithmExecution(name, spec.domain, "success", spec.produces))
            except Exception as exc:
                executions.append(AlgorithmExecution(name, spec.domain, "failed", spec.produces, f"{type(exc).__name__}: {exc}"))
                failed.add(name)
                if self._stop_on_error or spec.required:
                    halted = True
        signal_items = tuple(signals)
        ranked: tuple[FusionResult, ...] = ()
        if signal_items:
            if self._fusion is None:
                raise ValueError("signals were supplied but no MultiDomainFusion is configured")
            ranked = tuple(x for x in self._fusion.rank(signal_items) if x.coverage >= minimum_coverage)
        return EngineReport(MappingProxyType(outputs), tuple(executions), ranked)
