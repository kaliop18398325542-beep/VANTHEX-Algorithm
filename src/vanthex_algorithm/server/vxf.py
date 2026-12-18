"""VXF v0.2: freshness-aware feedback-fused adaptive node selection.

Telemetry confidence decays with age. Stale measurements move toward a neutral
prior, and stale health observations no longer permanently eject a node.
This is an experimental scheduling policy, not a network proxy.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from threading import RLock
import time


@dataclass
class _NodeState:
    latency: float | None = None
    queue: float | None = None
    error_rate: float | None = None
    samples: int = 0
    last_updated: float | None = None


class VXFBalancer:
    """Freshness-aware VANTHEX adaptive fusion scheduler.

    Lower scores are better. Features are normalized by scales and capped at
    10. Missing or stale observations are blended toward a neutral prior of
    one normalized unit per feature. An uncertainty bonus encourages probing
    nodes whose telemetry is missing, stale, or based on few samples.

    observation_ttl controls exponential telemetry-confidence decay. Set it
    to None to disable age decay. clock is injectable for deterministic tests.
    """

    def __init__(
        self,
        nodes: Sequence[str],
        *,
        scales: tuple[float, float, float] = (0.2, 10.0, 0.05),
        weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
        alpha: float = 0.2,
        learning_rate: float = 0.15,
        exploration: float = 0.08,
        switch_margin: float = 0.05,
        max_error_rate: float | None = 0.8,
        min_samples_for_ejection: int = 5,
        observation_ttl: float | None = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not nodes or any(not isinstance(n, str) or not n for n in nodes):
            raise ValueError("nodes 必须是非空字符串序列")
        if len(set(nodes)) != len(nodes):
            raise ValueError("nodes 必须唯一")
        if len(scales) != 3 or any(not math.isfinite(x) or x <= 0 for x in scales):
            raise ValueError("scales 必须包含三个有限正数")
        if len(weights) != 3 or any(not math.isfinite(x) or x < 0 for x in weights):
            raise ValueError("weights 必须包含三个有限非负数")
        if sum(weights) <= 0:
            raise ValueError("weights 总和必须大于零")
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha 必须位于 (0, 1]")
        if not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("learning_rate 必须为有限非负数")
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration 必须为有限非负数")
        if not math.isfinite(switch_margin) or switch_margin < 0:
            raise ValueError("switch_margin 必须为有限非负数")
        if max_error_rate is not None and (
            not math.isfinite(max_error_rate) or not 0 <= max_error_rate <= 1
        ):
            raise ValueError("max_error_rate 必须为 None 或 [0, 1]")
        if (
            isinstance(min_samples_for_ejection, bool)
            or not isinstance(min_samples_for_ejection, int)
            or min_samples_for_ejection < 1
        ):
            raise ValueError("min_samples_for_ejection 必须为正整数")
        if observation_ttl is not None and (
            not math.isfinite(observation_ttl) or observation_ttl <= 0
        ):
            raise ValueError("observation_ttl 必须为 None 或有限正数")
        if not callable(clock):
            raise ValueError("clock 必须可调用")

        total = float(sum(weights))
        self._weights = [float(w) / total for w in weights]
        self._scales = tuple(float(x) for x in scales)
        self._alpha = float(alpha)
        self._learning_rate = float(learning_rate)
        self._exploration = float(exploration)
        self._switch_margin = float(switch_margin)
        self._max_error_rate = max_error_rate
        self._min_samples_for_ejection = min_samples_for_ejection
        self._observation_ttl = observation_ttl
        self._clock = clock
        self._states = {node: _NodeState() for node in nodes}
        self._total_samples = 0
        self._current: str | None = None
        self._lock = RLock()

    @property
    def nodes(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._states)

    @property
    def weights(self) -> tuple[float, float, float]:
        with self._lock:
            return tuple(self._weights)

    @property
    def current_node(self) -> str | None:
        with self._lock:
            return self._current

    def record(
        self,
        node: str,
        *,
        latency: float,
        queue_depth: float = 0.0,
        success: bool = True,
    ) -> None:
        """Record one completed request or one active health probe."""
        latency = float(latency)
        queue_depth = float(queue_depth)
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("latency 必须为有限非负数")
        if not math.isfinite(queue_depth) or queue_depth < 0:
            raise ValueError("queue_depth 必须为有限非负数")
        if not isinstance(success, bool):
            raise ValueError("success 必须为 bool")
        now = self._now()
        with self._lock:
            if node not in self._states:
                raise KeyError(node)
            state = self._states[node]
            state.latency = self._ewma(state.latency, latency)
            state.queue = self._ewma(state.queue, queue_depth)
            state.error_rate = self._ewma(
                state.error_rate, 0.0 if success else 1.0
            )
            state.samples += 1
            state.last_updated = now
            self._total_samples += 1

    def update_sla_pressure(
        self,
        *,
        latency_pressure: float = 0.0,
        queue_pressure: float = 0.0,
        error_pressure: float = 0.0,
    ) -> tuple[float, float, float]:
        """Adapt weights using non-negative relative SLA violations."""
        pressure = (latency_pressure, queue_pressure, error_pressure)
        if any(not math.isfinite(x) or x < 0 for x in pressure):
            raise ValueError("SLA pressure 必须为有限非负数")
        with self._lock:
            if self._learning_rate == 0:
                return tuple(self._weights)
            updated = [
                (max(weight, 1e-12) if value > 0 else weight)
                * math.exp(min(20.0, self._learning_rate * value))
                for weight, value in zip(self._weights, pressure)
            ]
            total = sum(updated)
            self._weights = [value / total for value in updated]
            return tuple(self._weights)

    def score(self, node: str) -> float:
        """Return the lower-is-better freshness-adjusted score."""
        now = self._now()
        with self._lock:
            if node not in self._states:
                raise KeyError(node)
            return self._score_locked(node, now)

    def select(self) -> str:
        """Choose a node with fresh-health filtering and route hysteresis."""
        now = self._now()
        with self._lock:
            eligible = [
                node for node, state in self._states.items()
                if not self._is_ejected(state, now)
            ]
            if not eligible:
                eligible = list(self._states)
            best = min(eligible, key=lambda node: self._score_locked(node, now))
            if self._current in eligible and best != self._current:
                current_score = self._score_locked(self._current, now)
                best_score = self._score_locked(best, now)
                if current_score - best_score <= self._switch_margin:
                    return self._current
            self._current = best
            return best

    def _now(self) -> float:
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError("clock 必须返回有限数值")
        return now

    def _freshness(self, state: _NodeState, now: float) -> float:
        if state.last_updated is None:
            return 0.0
        if self._observation_ttl is None:
            return 1.0
        age = max(0.0, now - state.last_updated)
        return math.exp(-age / self._observation_ttl)

    def _is_ejected(self, state: _NodeState, now: float) -> bool:
        if (
            self._max_error_rate is None
            or state.samples < self._min_samples_for_ejection
            or state.error_rate is None
        ):
            return False
        if self._observation_ttl is not None:
            age = max(0.0, now - (state.last_updated if state.last_updated is not None else now))
            if age > self._observation_ttl:
                return False
        return state.error_rate > self._max_error_rate

    def _score_locked(self, node: str, now: float) -> float:
        state = self._states[node]
        latency_scale, queue_scale, error_scale = self._scales
        freshness = self._freshness(state, now)
        observed = (
            1.0 if state.latency is None else min(10.0, state.latency / latency_scale),
            1.0 if state.queue is None else min(10.0, state.queue / queue_scale),
            1.0 if state.error_rate is None else min(10.0, state.error_rate / error_scale),
        )
        # Stale telemetry is pulled toward a neutral prior, not trusted forever.
        features = tuple(
            freshness * value + (1.0 - freshness) for value in observed
        )
        exploitation = sum(w * x for w, x in zip(self._weights, features))
        if self._exploration == 0:
            return exploitation
        sample_uncertainty = (
            math.sqrt(math.log1p(self._total_samples) / (1.0 + state.samples))
            if self._total_samples else 1.0
        )
        uncertainty = min(1.0, max(sample_uncertainty, 1.0 - freshness))
        return exploitation - self._exploration * uncertainty

    def _ewma(self, previous: float | None, observed: float) -> float:
        if previous is None:
            return observed
        return self._alpha * observed + (1.0 - self._alpha) * previous
