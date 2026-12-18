"""VXF v0.1: feedback-fused adaptive node selection.

This is an experimental scheduling policy, not a network proxy. It combines
normalized latency, queue pressure and error observations; adapts objective
weights from SLA pressure; adds a bounded exploration bonus; and uses a
switching margin to reduce route churn.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence
from threading import RLock


@dataclass
class _NodeState:
    latency: float | None = None
    queue: float | None = None
    error_rate: float = 0.0
    samples: int = 0


class VXFBalancer:
    """VANTHEX Adaptive Fusion scheduler, experimental version 0.1.

    Parameters
    ----------
    nodes:
        Unique non-empty node identifiers.
    scales:
        Reference scales for latency (seconds), queue depth and error rate.
        A feature is normalized by its scale and capped at 10.
    weights:
        Initial non-negative weights in (latency, queue, error) order.
    alpha:
        EWMA update factor for telemetry.
    learning_rate:
        Multiplicative-weights learning rate for SLA pressure adaptation.
    exploration:
        Strength of the uncertainty bonus; zero disables exploration.
    switch_margin:
        A new node must improve the current score by more than this margin
        before the selected route changes.
    max_error_rate / min_samples_for_ejection:
        Optional soft-health guard. A node is excluded after enough samples
        when its EWMA error rate reaches the configured threshold.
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
        if isinstance(min_samples_for_ejection, bool) or not isinstance(min_samples_for_ejection, int) or min_samples_for_ejection < 1:
            raise ValueError("min_samples_for_ejection 必须为正整数")

        total = float(sum(weights))
        self._weights = [float(w) / total for w in weights]
        self._scales = tuple(float(x) for x in scales)
        self._alpha = float(alpha)
        self._learning_rate = float(learning_rate)
        self._exploration = float(exploration)
        self._switch_margin = float(switch_margin)
        self._max_error_rate = max_error_rate
        self._min_samples_for_ejection = min_samples_for_ejection
        self._states = {node: _NodeState() for node in nodes}
        self._total_samples = 0
        self._current: str | None = None
        self._lock = RLock()

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(self._states)

    @property
    def weights(self) -> tuple[float, float, float]:
        """Current normalized (latency, queue, error) objective weights."""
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
        """Record one completed request's observed telemetry."""
        if node not in self._states:
            raise KeyError(node)
        latency = float(latency)
        queue_depth = float(queue_depth)
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("latency 必须为有限非负数")
        if not math.isfinite(queue_depth) or queue_depth < 0:
            raise ValueError("queue_depth 必须为有限非负数")
        if not isinstance(success, bool):
            raise ValueError("success 必须为 bool")
        with self._lock:
            state = self._states[node]
            state.latency = self._ewma(state.latency, latency)
            state.queue = self._ewma(state.queue, queue_depth)
            state.error_rate = self._ewma(state.error_rate, 0.0 if success else 1.0)
            state.samples += 1
            self._total_samples += 1

    def update_sla_pressure(
        self,
        *,
        latency_pressure: float = 0.0,
        queue_pressure: float = 0.0,
        error_pressure: float = 0.0,
    ) -> tuple[float, float, float]:
        """Increase objective weights for currently violated SLA dimensions.

        Each pressure is a non-negative relative violation, e.g.
        max(0, observed_p95 / latency_slo - 1). Updates use multiplicative
        weights followed by normalization.
        """
        pressure = (latency_pressure, queue_pressure, error_pressure)
        if any(not math.isfinite(x) or x < 0 for x in pressure):
            raise ValueError("SLA pressure 必须为有限非负数")
        with self._lock:
            if self._learning_rate == 0:
                return tuple(self._weights)
            updated = [
                (max(weight, 1e-12) if value > 0 else weight) * math.exp(min(20.0, self._learning_rate * value))
                for weight, value in zip(self._weights, pressure)
            ]
            total = sum(updated)
            self._weights = [value / total for value in updated]
            return tuple(self._weights)

    def score(self, node: str) -> float:
        """Return the current lower-is-better fused node score."""
        with self._lock:
            if node not in self._states:
                raise KeyError(node)
            return self._score_locked(node)

    def select(self) -> str:
        """Choose a node, applying health filtering and route hysteresis."""
        with self._lock:
            eligible = [
                node for node, state in self._states.items()
                if not self._is_ejected(state)
            ]
            if not eligible:
                # Fail open rather than deadlock the caller if all nodes are
                # unhealthy; choose the least-bad observed node.
                eligible = list(self._states)
            best = min(eligible, key=lambda node: self._score_locked(node))
            if self._current in eligible and best != self._current:
                current_score = self._score_locked(self._current)
                best_score = self._score_locked(best)
                if current_score - best_score <= self._switch_margin:
                    return self._current
            self._current = best
            return best

    def _is_ejected(self, state: _NodeState) -> bool:
        return (
            self._max_error_rate is not None
            and state.samples >= self._min_samples_for_ejection
            and state.error_rate > self._max_error_rate
        )

    def _score_locked(self, node: str) -> float:
        state = self._states[node]
        latency_scale, queue_scale, error_scale = self._scales
        latency = latency_scale if state.latency is None else state.latency
        queue = queue_scale if state.queue is None else state.queue
        features = (
            min(10.0, latency / latency_scale),
            min(10.0, queue / queue_scale),
            min(10.0, state.error_rate / error_scale),
        )
        exploitation = sum(w * x for w, x in zip(self._weights, features))
        if self._exploration == 0 or self._total_samples == 0:
            return exploitation
        uncertainty = min(1.0, math.sqrt(
            math.log1p(self._total_samples) / (1.0 + state.samples)
        ))
        return exploitation - self._exploration * uncertainty

    def _ewma(self, previous: float | None, observed: float) -> float:
        if previous is None:
            return observed
        return self._alpha * observed + (1.0 - self._alpha) * previous
