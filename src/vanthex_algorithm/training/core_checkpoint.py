"""Portable, JSON-compatible training checkpoint helpers."""
from __future__ import annotations
import math
from collections.abc import Sequence

from .autograd import Tensor
from .batching import MiniBatchSampler
from .core_loop import TrainingLoop


def create_training_checkpoint(parameters: Sequence[Tensor], loop: TrainingLoop,
                               sampler: MiniBatchSampler | None = None) -> dict[str, object]:
    params = list(parameters)
    if not params or any(not isinstance(p, Tensor) or not p.requires_grad for p in params):
        raise ValueError("parameters must be a non-empty sequence of trainable Tensors")
    if len({id(p) for p in params}) != len(params):
        raise ValueError("parameters must not contain duplicates")
    return {
        "format_version": 1,
        "parameters": [{"shape": list(p.shape), "data": list(p.data)} for p in params],
        "training": loop.state_dict(),
        "sampler": sampler.state_dict() if sampler is not None else None,
    }


def restore_training_checkpoint(checkpoint: dict[str, object], parameters: Sequence[Tensor],
                                loop: TrainingLoop,
                                sampler: MiniBatchSampler | None = None) -> None:
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("unsupported or malformed training checkpoint")
    params = list(parameters)
    saved = checkpoint.get("parameters")
    if not params or not isinstance(saved, list) or len(saved) != len(params):
        raise ValueError("checkpoint parameter count does not match model parameters")
    if any(not isinstance(p, Tensor) or not p.requires_grad for p in params):
        raise ValueError("parameters must be trainable Tensors")
    if len({id(p) for p in params}) != len(params):
        raise ValueError("parameters must not contain duplicates")

    restored_values: list[tuple[float, ...]] = []
    for parameter, item in zip(params, saved):
        if not isinstance(item, dict) or item.get("shape") != list(parameter.shape):
            raise ValueError("checkpoint parameter shape does not match")
        data = item.get("data")
        if not isinstance(data, list) or len(data) != parameter.numel:
            raise ValueError("checkpoint parameter data has invalid dimensions")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in data):
            raise ValueError("checkpoint parameter data must be finite numbers")
        restored_values.append(tuple(float(v) for v in data))

    training_state = checkpoint.get("training")
    if not isinstance(training_state, dict):
        raise ValueError("checkpoint training state is missing")
    # Validate optimizer state on a disposable loop before mutating live objects.
    candidate_loop = TrainingLoop(loop.optimizer, max_grad_norm=loop.max_grad_norm)
    candidate_loop.load_state_dict(training_state)
    saved_sizes = training_state.get("parameter_sizes")
    if saved_sizes is not None and tuple(saved_sizes) != tuple(p.numel for p in params):
        raise ValueError("checkpoint optimizer parameter layout does not match")

    sampler_state = checkpoint.get("sampler")
    candidate_sampler = None
    if sampler is None:
        if sampler_state is not None:
            raise ValueError("checkpoint contains sampler state but no sampler was supplied")
    else:
        if not isinstance(sampler_state, dict):
            raise ValueError("checkpoint sampler state is missing")
        candidate_sampler = MiniBatchSampler(
            sampler.dataset_size, sampler.batch_size, shuffle=sampler.shuffle,
            seed=sampler.seed, drop_last=sampler.drop_last,
        )
        candidate_sampler.load_state_dict(sampler_state)

    # All payloads are validated; now restore the live objects.
    for parameter, values in zip(params, restored_values):
        parameter.data = values
        parameter.zero_grad()
    loop.load_state_dict(training_state)
    if sampler is not None and candidate_sampler is not None:
        sampler.load_state_dict(candidate_sampler.state_dict())
