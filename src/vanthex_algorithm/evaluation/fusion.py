"""Cross-domain evaluation engine for calibrated algorithm and service metrics."""
from __future__ import annotations
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import math
from threading import RLock
import time

@dataclass(frozen=True)
class MetricSpec:
    """A calibrated metric definition; lower normalized cost is always better."""
    name: str
    domain: str
    minimum: float
    maximum: float
    direction: str = "lower"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("metric name must be a non-empty string")
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("domain must be a non-empty string")
        if (not math.isfinite(self.minimum) or not math.isfinite(self.maximum)
                or self.maximum <= self.minimum):
            raise ValueError("metric bounds must be finite and maximum > minimum")
        if self.direction not in {"lower", "higher"}:
            raise ValueError("direction must be 'lower' or 'higher'")
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("weight must be finite and non-negative")

    def normalize(self, value: float) -> float:
        scaled = min(1.0, max(0.0, (value - self.minimum) / (self.maximum - self.minimum)))
        return scaled if self.direction == "lower" else 1.0 - scaled

@dataclass(frozen=True)
class MetricResult:
    name: str
    domain: str
    normalized_score: float
    confidence: float
    samples: int

@dataclass(frozen=True)
class EvaluationReport:
    subject_id: str
    score: float | None
    coverage: float
    observed_metrics: int
    status: str
    metrics: tuple[MetricResult, ...]

@dataclass
class _MetricState:
    value: float
    confidence: float
    samples: int
    updated_at: float

class FusionEvaluationEngine:
    """EWMA-smoothed, confidence-aware evaluation across heterogeneous domains.

    Scores are in [0, 1], where lower is better. Missing or stale metrics are
    excluded and reduce coverage. Low-coverage reports are not passes.
    """
    def __init__(
        self, metrics: Iterable[MetricSpec], *, alpha: float = 0.2,
        min_coverage: float = 0.5, max_age_seconds: float | None = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        specs = tuple(metrics)
        self._specs = {spec.name: spec for spec in specs}
        if not specs or len(self._specs) != len(specs):
            raise ValueError("at least one metric with unique names is required")
        if sum(spec.weight for spec in specs) <= 0:
            raise ValueError("at least one metric weight must be positive")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if isinstance(min_coverage, bool) or not isinstance(min_coverage, (int, float)) or not math.isfinite(min_coverage) or not 0 <= min_coverage <= 1:
            raise ValueError("min_coverage must be in [0, 1]")
        if max_age_seconds is not None and (isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, (int, float)) or not math.isfinite(max_age_seconds) or max_age_seconds <= 0):
            raise ValueError("max_age_seconds must be positive or None")
        self.alpha = float(alpha)
        self.min_coverage = float(min_coverage)
        self.max_age_seconds = None if max_age_seconds is None else float(max_age_seconds)
        self._clock = clock
        self._total_weight = sum(spec.weight for spec in specs)
        self._states: dict[str, dict[str, _MetricState]] = {}
        self._lock = RLock()

    @property
    def metric_names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def observe(self, subject_id: str, metric: str, *, value: float, confidence: float = 1.0) -> None:
        """Add a measurement; repeated observations are EWMA-smoothed."""
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise ValueError("subject_id must be a non-empty string")
        if metric not in self._specs:
            raise KeyError(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("value must be a finite number")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        now = self._clock()
        if not math.isfinite(now):
            raise ValueError("clock must return a finite timestamp")
        with self._lock:
            subject = self._states.setdefault(subject_id, {})
            previous = subject.get(metric)
            if previous is None:
                subject[metric] = _MetricState(float(value), float(confidence), 1, now)
            else:
                a = self.alpha
                previous.value = a * float(value) + (1.0 - a) * previous.value
                previous.confidence = a * float(confidence) + (1.0 - a) * previous.confidence
                previous.samples += 1
                previous.updated_at = now

    def evaluate(self, subject_id: str) -> EvaluationReport:
        """Return a consistent score, evidence coverage, and per-metric detail."""
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise ValueError("subject_id must be a non-empty string")
        now = self._clock()
        with self._lock:
            subject = self._states.get(subject_id, {})
            details = []
            weighted_cost = effective_weight = 0.0
            for name, spec in self._specs.items():
                state = subject.get(name)
                if state is None:
                    continue
                if self.max_age_seconds is not None and max(0.0, now - state.updated_at) > self.max_age_seconds:
                    continue
                normalized = spec.normalize(state.value)
                details.append(MetricResult(name, spec.domain, normalized, state.confidence, state.samples))
                contribution = spec.weight * state.confidence
                weighted_cost += normalized * contribution
                effective_weight += contribution
            coverage = effective_weight / self._total_weight
            score = weighted_cost / effective_weight if effective_weight > 0 else None
            status = "evaluated" if score is not None and coverage >= self.min_coverage else "insufficient_data"
            return EvaluationReport(subject_id, score, min(1.0, coverage), len(details), status, tuple(details))

    def set_weights(self, weights: Mapping[str, float]) -> None:
        """Replace weights explicitly; automatic SLA adaptation is disabled."""
        if set(weights) != set(self._specs):
            raise ValueError("weights must define every configured metric exactly once")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in weights.values()):
            raise ValueError("weights must be finite non-negative numbers")
        if sum(weights.values()) <= 0:
            raise ValueError("at least one metric weight must be positive")
        with self._lock:
            self._specs = {
                name: MetricSpec(spec.name, spec.domain, spec.minimum, spec.maximum, spec.direction, float(weights[name]))
                for name, spec in self._specs.items()
            }
            self._total_weight = sum(spec.weight for spec in self._specs.values())

    def reset(self, subject_id: str | None = None) -> None:
        """Clear one subject or all accumulated observations."""
        with self._lock:
            if subject_id is None:
                self._states.clear()
            else:
                self._states.pop(subject_id, None)
