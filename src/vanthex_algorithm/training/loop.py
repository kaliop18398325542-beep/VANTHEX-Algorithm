"""Small optimizer-connected training loop over caller-provided batches."""
from __future__ import annotations
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import math

from .autograd import Tensor
from .optimizers import AdamW, AdamWState, SGD, clip_grad_norm

Optimizer = SGD | AdamW

@dataclass(frozen=True)
class StepMetrics:
    step: int
    loss: float
    gradient_norm: float

class TrainingLoop:
    """Train caller-owned leaf parameter tensors using scalar Tensor losses.

    The caller owns the model forward pass and dataset. loss_fn(batch) must
    return a scalar Tensor connected to the supplied trainable parameters.
    """
    def __init__(self, optimizer: Optimizer, *, max_grad_norm: float | None = None) -> None:
        if not isinstance(optimizer, (SGD, AdamW)):
            raise TypeError("optimizer must be SGD or AdamW")
        if max_grad_norm is not None:
            limit = float(max_grad_norm)
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("max_grad_norm must be finite and positive")
            self.max_grad_norm: float | None = limit
        else:
            self.max_grad_norm = None
        self.optimizer = optimizer
        self.step_count = 0
        self._states: list[AdamWState | None] = []
        self._parameter_sizes: tuple[int, ...] | None = None

    def train_batch(self, batch: object, loss_fn: Callable[[object], Tensor],
                    parameters: Sequence[Tensor]) -> StepMetrics:
        params = list(parameters)
        if not params or any(not isinstance(p, Tensor) or not p.requires_grad for p in params):
            raise ValueError("parameters must be a non-empty sequence of trainable Tensors")
        if len({id(p) for p in params}) != len(params):
            raise ValueError("parameters must not contain duplicate Tensor objects")
        signature = tuple(parameter.numel for parameter in params)
        if self._parameter_sizes is not None and signature != self._parameter_sizes:
            raise ValueError("parameter count/order/shapes must remain stable across training steps")
        for parameter in params:
            parameter.zero_grad()

        loss = loss_fn(batch)
        if not isinstance(loss, Tensor) or loss.shape != () or not loss.requires_grad:
            raise ValueError("loss_fn must return a scalar Tensor requiring gradients")
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ArithmeticError("loss must be finite")
        loss.backward()

        gradients, lengths = [], []
        for parameter in params:
            grad = parameter.grad or tuple(0.0 for _ in parameter.data)
            if len(grad) != parameter.numel or not all(math.isfinite(v) for v in grad):
                raise ArithmeticError("parameter gradient is missing, malformed, or non-finite")
            lengths.append(len(grad))
            gradients.extend(grad)

        if self.max_grad_norm is not None:
            gradients, original_norm = clip_grad_norm(gradients, self.max_grad_norm)
        else:
            original_norm = math.sqrt(math.fsum(v * v for v in gradients))
            if not math.isfinite(original_norm):
                raise ArithmeticError("global gradient norm overflow")

        if len(self._states) < len(params):
            self._states.extend([None] * (len(params) - len(self._states)))
        updates, next_states, offset = [], [], 0
        for index, (parameter, length) in enumerate(zip(params, lengths)):
            grad = gradients[offset:offset + length]
            offset += length
            if isinstance(self.optimizer, AdamW):
                updated, state = self.optimizer.step(parameter.data, grad, self._states[index])
                updates.append(tuple(updated))
                next_states.append(state)
            else:
                updates.append(tuple(self.optimizer.step(parameter.data, grad)))
                next_states.append(None)

        # Commit only after every optimizer calculation succeeds.
        for parameter, updated in zip(params, updates):
            parameter.data = updated
            parameter.zero_grad()
        self._states = next_states
        self._parameter_sizes = signature
        self.step_count += 1
        return StepMetrics(self.step_count, loss_value, original_norm)

    def fit(self, batches: Iterable[object], loss_fn: Callable[[object], Tensor],
            parameters: Sequence[Tensor], *, max_steps: int | None = None) -> list[StepMetrics]:
        if max_steps is not None and (
            not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0
        ):
            raise ValueError("max_steps must be a non-negative integer or None")
        results = []
        for batch in batches:
            if max_steps is not None and len(results) >= max_steps:
                break
            results.append(self.train_batch(batch, loss_fn, parameters))
        return results

    def state_dict(self) -> dict[str, object]:
        states = []
        for state in self._states:
            states.append(None if state is None else {
                "step": state.step, "first_moment": list(state.first_moment),
                "second_moment": list(state.second_moment)})
        return {"optimizer": type(self.optimizer).__name__, "step_count": self.step_count,
                "states": states, "max_grad_norm": self.max_grad_norm,
                "parameter_sizes": list(self._parameter_sizes) if self._parameter_sizes is not None else None}

    def load_state_dict(self, state: dict[str, object]) -> None:
        if state.get("optimizer") != type(self.optimizer).__name__:
            raise ValueError("checkpoint optimizer type does not match")
        step_count = state.get("step_count")
        if not isinstance(step_count, int) or isinstance(step_count, bool) or step_count < 0:
            raise ValueError("checkpoint step_count must be a non-negative integer")
        if state.get("max_grad_norm") != self.max_grad_norm:
            raise ValueError("checkpoint gradient clipping configuration does not match")
        raw_sizes = state.get("parameter_sizes")
        if raw_sizes is not None and (
            not isinstance(raw_sizes, list)
            or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in raw_sizes)
        ):
            raise ValueError("checkpoint parameter_sizes must be positive integers or None")
        raw_states = state.get("states")
        if not isinstance(raw_states, list):
            raise ValueError("checkpoint states must be a list")
        restored = []
        for item in raw_states:
            if item is None:
                restored.append(None)
                continue
            if not isinstance(item, dict):
                raise ValueError("invalid optimizer state entry")
            step, first, second = item.get("step"), item.get("first_moment"), item.get("second_moment")
            if (not isinstance(step, int) or isinstance(step, bool) or step < 0
                or not isinstance(first, list) or not isinstance(second, list)):
                raise ValueError("invalid AdamW checkpoint state")
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in first + second):
                raise ValueError("optimizer checkpoint contains non-finite moments")
            if any(v < 0 for v in second):
                raise ValueError("AdamW second moments must be non-negative")
            restored.append(AdamWState(step, [float(v) for v in first], [float(v) for v in second]))
        if raw_sizes is not None and len(raw_sizes) != len(restored):
            raise ValueError("checkpoint parameter sizes and optimizer states differ in length")
        if isinstance(self.optimizer, SGD) and any(item is not None for item in restored):
            raise ValueError("SGD checkpoint must not contain AdamW moment state")
        if raw_sizes is not None:
            for size, item in zip(raw_sizes, restored):
                if item is not None and (
                    len(item.first_moment) != size or len(item.second_moment) != size
                ):
                    raise ValueError("AdamW moment dimensions do not match parameter sizes")
        self.step_count, self._states = step_count, restored
        self._parameter_sizes = tuple(raw_sizes) if raw_sizes is not None else None
