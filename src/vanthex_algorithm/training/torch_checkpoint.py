"""Atomic PyTorch training checkpoint save/restore helpers.

Checkpoint payloads contain model, optimizer and optional scheduler state,
training step, and CPU/CUDA RNG state. Loading uses PyTorch's restricted
weights-only unpickler and never executes arbitrary checkpoint objects.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any


_FORMAT = "vanthex.torch-training-checkpoint.v1"


def save_torch_training_checkpoint(
    path: str | os.PathLike[str],
    model,
    optimizer,
    *,
    scheduler=None,
    step: int,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a resumable training state and return file metadata."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "save_torch_training_checkpoint requires vanthex-algorithm[torch]"
        ) from exc

    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary or None")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": _FORMAT,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng_cpu": torch.random.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "metadata": metadata or {},
    }
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return {
        "path": str(destination),
        "step": step,
        "bytes": destination.stat().st_size,
    }


def load_torch_training_checkpoint(
    path: str | os.PathLike[str],
    model,
    optimizer,
    *,
    scheduler=None,
    map_location: str = "cpu",
    restore_rng: bool = True,
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Restore state after validating optional expected metadata fields."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "load_torch_training_checkpoint requires vanthex-algorithm[torch]"
        ) from exc

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")
    if not isinstance(restore_rng, bool):
        raise TypeError("restore_rng must be a boolean")
    if expected_metadata is not None and not isinstance(expected_metadata, dict):
        raise TypeError("expected_metadata must be a dictionary or None")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "this PyTorch version must support torch.load(weights_only=True)"
        ) from exc
    if not isinstance(payload, dict) or payload.get("format") != _FORMAT:
        raise ValueError("unsupported or invalid VANTHEX training checkpoint")
    required = {"step", "model", "optimizer", "scheduler", "rng_cpu", "rng_cuda", "metadata"}
    if not required.issubset(payload):
        raise ValueError("training checkpoint is missing required state")
    if (not isinstance(payload["step"], int) or isinstance(payload["step"], bool)
            or payload["step"] < 0):
        raise ValueError("checkpoint step must be a non-negative integer")
    if not isinstance(payload["metadata"], dict):
        raise ValueError("checkpoint metadata must be a dictionary")
    for key, expected_value in (expected_metadata or {}).items():
        if payload["metadata"].get(key) != expected_value:
            raise ValueError(f"checkpoint metadata mismatch for {key!r}")

    saved_scheduler = payload["scheduler"]
    if saved_scheduler is not None and scheduler is None:
        raise ValueError("checkpoint contains scheduler state but no scheduler was supplied")
    if saved_scheduler is None and scheduler is not None:
        raise ValueError("scheduler was supplied but checkpoint has no scheduler state")
    if restore_rng:
        if not isinstance(payload["rng_cpu"], torch.Tensor):
            raise ValueError("checkpoint CPU RNG state is invalid")
        if not isinstance(payload["rng_cuda"], list):
            raise ValueError("checkpoint CUDA RNG state is invalid")
        if payload["rng_cuda"] and torch.cuda.is_available():
            if len(payload["rng_cuda"]) != torch.cuda.device_count():
                raise ValueError("checkpoint CUDA RNG device count does not match this host")

    # Validate all compatibility conditions before mutating live training state.
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    if saved_scheduler is not None:
        scheduler.load_state_dict(saved_scheduler)

    if restore_rng:
        torch.random.set_rng_state(payload["rng_cpu"].cpu())
        if payload["rng_cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["rng_cuda"])

    return {
        "step": int(payload["step"]),
        "metadata": payload["metadata"],
        "scheduler_restored": saved_scheduler is not None,
        "rng_restored": restore_rng,
    }
