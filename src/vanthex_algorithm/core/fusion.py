"""Modality-agnostic, confidence-aware multi-domain decision fusion.

This module fuses *comparable decision features*, not raw images/audio/point clouds.
Domain-specific algorithms must first produce calibrated scalar signals.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Iterable, Mapping


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    modality: str
    minimum: float
    maximum: float
    direction: str = "lower"

    def __post_init__(self) -> None:
        if not self.name or not self.modality:
            raise ValueError("name and modality must be non-empty")
        if not math.isfinite(self.minimum) or not math.isfinite(self.maximum):
            raise ValueError("feature bounds must be finite")
        if self.maximum <= self.minimum:
            raise ValueError("maximum must be greater than minimum")
        if self.direction not in {"lower", "higher"}:
            raise ValueError("direction must be 'lower' or 'higher'")

    def normalize(self, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("signal value must be finite")
        value = min(self.maximum, max(self.minimum, value))
        span = self.maximum - self.minimum
        if math.isfinite(span):
            scaled = (value - self.minimum) / span
        else:
            scale = max(abs(self.minimum), abs(self.maximum))
            low, high = self.minimum / scale, self.maximum / scale
            scaled = (value / scale - low) / (high - low)
        return scaled if self.direction == "lower" else 1.0 - scaled


@dataclass(frozen=True)
class Signal:
    candidate_id: str
    feature: str
    value: float
    confidence: float = 1.0


@dataclass(frozen=True)
class FusionResult:
    candidate_id: str
    score: float
    coverage: float
    observed_features: int


class MultiDomainFusion:
    """Rank candidates by confidence-weighted, normalized heterogeneous signals.

    Lower scores are better. Missing features are not fabricated: they reduce
    coverage, while the score is normalized over only the observed effective
    weights. Callers should set a minimum coverage threshold for safety-critical
    decisions rather than interpreting a low-coverage score as complete.
    """

    def __init__(
        self,
        features: Iterable[FeatureSpec],
        weights: Mapping[str, float] | None = None,
        *,
        learning_rate: float = 0.05,
    ) -> None:
        feature_list = list(features)
        specs = {item.name: item for item in feature_list}
        if not specs:
            raise ValueError("at least one feature specification is required")
        if len(specs) != len(feature_list):
            raise ValueError("feature names must be unique")
        supplied = dict(weights or {})
        if set(supplied) - set(specs):
            raise ValueError("weights contain unknown feature names")
        self._specs = specs
        self._weights = {name: float(supplied.get(name, 1.0)) for name in specs}
        if any(not math.isfinite(w) or w < 0 for w in self._weights.values()):
            raise ValueError("weights must be finite and non-negative")
        if sum(self._weights.values()) <= 0:
            raise ValueError("at least one feature weight must be positive")
        if not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("learning_rate must be finite and non-negative")
        self._learning_rate = learning_rate
        self._normalize_weights()

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    def _normalize_weights(self) -> None:
        scale = max(self._weights.values())
        scaled = {key: value / scale for key, value in self._weights.items()}
        total = sum(scaled.values())
        self._weights = {key: value / total for key, value in scaled.items()}

    def rank(self, signals: Iterable[Signal]) -> tuple[FusionResult, ...]:
        grouped: dict[str, dict[str, Signal]] = {}
        for signal in signals:
            if not signal.candidate_id:
                raise ValueError("candidate_id must be non-empty")
            if signal.feature not in self._specs:
                raise ValueError(f"unknown feature: {signal.feature}")
            if not math.isfinite(signal.confidence) or not 0 <= signal.confidence <= 1:
                raise ValueError("confidence must be finite and within [0, 1]")
            if not math.isfinite(signal.value):
                raise ValueError("signal value must be finite")
            candidate = grouped.setdefault(signal.candidate_id, {})
            if signal.feature in candidate:
                raise ValueError("duplicate candidate/feature signal")
            candidate[signal.feature] = signal

        total_weight = sum(self._weights.values())
        results: list[FusionResult] = []
        for candidate_id, observed in grouped.items():
            effective: list[tuple[float, float]] = []
            for name, signal in observed.items():
                weight = self._weights[name] * signal.confidence
                if weight > 0:
                    effective.append((self._specs[name].normalize(signal.value), weight))
            denominator = sum(weight for _, weight in effective)
            if denominator == 0:
                score = 1.0
            else:
                score = sum(value * weight for value, weight in effective) / denominator
            results.append(FusionResult(
                candidate_id=candidate_id,
                score=score,
                coverage=denominator / total_weight,
                observed_features=len(observed),
            ))
        return tuple(sorted(results, key=lambda item: (item.score, -item.coverage, item.candidate_id)))

    def update_from_pressure(self, pressure: Mapping[str, float]) -> dict[str, float]:
        """Increase weights for dimensions under measured pressure.

        Pressure values are non-negative relative violations supplied by the
        caller (for example, normalized SLA or task-quality shortfall).
        """
        if set(pressure) - set(self._specs):
            raise ValueError("pressure contains unknown feature names")
        if any(not math.isfinite(v) or v < 0 for v in pressure.values()):
            raise ValueError("pressure values must be finite and non-negative")
        if self._learning_rate == 0:
            return self.weights
        updated = {}
        for name, weight in self._weights.items():
            amount = pressure.get(name, 0.0)
            updated[name] = max(weight, 1e-12) * math.exp(min(20.0, self._learning_rate * amount))
        self._weights = updated
        self._normalize_weights()
        return self.weights
