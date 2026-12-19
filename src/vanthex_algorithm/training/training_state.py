"""Versioned optimizer and resumable training-state persistence."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from typing import Mapping

from .core import Adam, SGD
from .weights import ParameterRegistry


def optimizer_state_dict(optimizer: Adam | SGD) -> dict[str, object]:
    """Return a JSON-safe snapshot of optimizer configuration and moments."""
    if isinstance(optimizer, Adam):
        return {
            "type": "Adam",
            "learning_rate": optimizer.learning_rate,
            "beta1": optimizer.beta1,
            "beta2": optimizer.beta2,
            "epsilon": optimizer.epsilon,
            "weight_decay": optimizer.weight_decay,
            "step_count": optimizer._step_count,
            "first": list(optimizer._first),
            "second": list(optimizer._second),
        }
    if isinstance(optimizer, SGD):
        return {
            "type": "SGD",
            "learning_rate": optimizer.learning_rate,
            "momentum": optimizer.momentum,
            "weight_decay": optimizer.weight_decay,
            "velocity": list(optimizer._velocity),
        }
    raise TypeError("only VANTHEX Adam and SGD optimizers are supported")


def _finite_state_vector(value, name: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain only finite numbers")
    return result


def load_optimizer_state(optimizer: Adam | SGD, state: Mapping[str, object]) -> None:
    """Validate a complete optimizer snapshot before mutating optimizer state."""
    if not isinstance(state, Mapping):
        raise ValueError("optimizer state must be a mapping")
    kind = state.get("type")
    if isinstance(optimizer, Adam) and kind == "Adam":
        expected = {
            "learning_rate": optimizer.learning_rate,
            "beta1": optimizer.beta1,
            "beta2": optimizer.beta2,
            "epsilon": optimizer.epsilon,
            "weight_decay": optimizer.weight_decay,
        }
        for key, current in expected.items():
            value = state.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"invalid Adam configuration field: {key}")
            if not math.isfinite(float(value)) or float(value) != current:
                raise ValueError(f"Adam configuration mismatch: {key}")
        step = state.get("step_count")
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("Adam step_count must be a non-negative integer")
        first = _finite_state_vector(state.get("first"), "Adam first moment")
        second = _finite_state_vector(state.get("second"), "Adam second moment")
        if len(first) != len(second) or (step == 0 and (first or second)) or (step > 0 and not first):
            raise ValueError("inconsistent Adam moment vectors and step count")
        if any(value < 0 for value in second):
            raise ValueError("Adam second moments must be non-negative")
        optimizer._step_count, optimizer._first, optimizer._second = step, first, second
        return
    if isinstance(optimizer, SGD) and kind == "SGD":
        expected = {
            "learning_rate": optimizer.learning_rate,
            "momentum": optimizer.momentum,
            "weight_decay": optimizer.weight_decay,
        }
        for key, current in expected.items():
            value = state.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"invalid SGD configuration field: {key}")
            if not math.isfinite(float(value)) or float(value) != current:
                raise ValueError(f"SGD configuration mismatch: {key}")
        velocity = _finite_state_vector(state.get("velocity"), "SGD velocity")
        optimizer._velocity = velocity
        return
    raise ValueError("optimizer type does not match checkpoint")


def save_training_state(
    path: str | os.PathLike,
    registry: ParameterRegistry,
    optimizer: Adam | SGD,
    *,
    epoch: int,
    global_step: int,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Atomically save model weights and optimizer state for training resume."""
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError("epoch must be a non-negative integer")
    if not isinstance(global_step, int) or isinstance(global_step, bool) or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "vanthex-training-state-v1",
        "parameters": registry.state_dict(),
        "optimizer": optimizer_state_dict(optimizer),
        "epoch": epoch,
        "global_step": global_step,
        "metadata": dict(metadata or {}),
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":"), sort_keys=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(target.parent),
            prefix=f".{target.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_training_state(
    path: str | os.PathLike,
    registry: ParameterRegistry,
    optimizer: Adam | SGD,
    *,
    strict: bool = True,
) -> dict[str, object]:
    """Restore model and optimizer after validating the complete state document."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("unable to read valid VANTHEX training checkpoint") from exc
    if not isinstance(payload, dict) or payload.get("format") != "vanthex-training-state-v1":
        raise ValueError("unsupported training checkpoint format")
    parameters = payload.get("parameters")
    state = payload.get("optimizer")
    metadata = payload.get("metadata", {})
    epoch, global_step = payload.get("epoch"), payload.get("global_step")
    if not isinstance(parameters, dict) or not isinstance(state, dict) or not isinstance(metadata, dict):
        raise ValueError("malformed training checkpoint")
    if (not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0 or
            not isinstance(global_step, int) or isinstance(global_step, bool) or global_step < 0):
        raise ValueError("invalid epoch or global_step")
    # Validate optimizer state on a disposable optimizer before changing model weights.
    if isinstance(optimizer, Adam):
        probe = Adam(optimizer.learning_rate, optimizer.beta1, optimizer.beta2,
                     optimizer.epsilon, optimizer.weight_decay)
    elif isinstance(optimizer, SGD):
        probe = SGD(optimizer.learning_rate, optimizer.momentum, optimizer.weight_decay)
    else:
        raise TypeError("only VANTHEX Adam and SGD optimizers are supported")
    load_optimizer_state(probe, state)
    expected_moment_size = sum(
        len(parameter.data) for parameter in registry.parameters(trainable_only=True)
    )
    if isinstance(probe, Adam):
        moment_vectors = (probe._first, probe._second)
    else:
        moment_vectors = (probe._velocity,)
    if any(vector and len(vector) != expected_moment_size for vector in moment_vectors):
        raise ValueError("optimizer moment vector size does not match trainable parameters")
    registry.load_state_dict(parameters, strict=strict)
    load_optimizer_state(optimizer, state)
    return {"epoch": epoch, "global_step": global_step, "metadata": metadata}
