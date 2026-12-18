"""Portable JSON weight checkpoints for the reference training backend."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from collections.abc import Mapping

from .weights import ParameterRegistry


def save_weights(path: str | os.PathLike, registry: ParameterRegistry, *,
                 metadata: Mapping[str, object] | None = None) -> None:
    """Atomically save named model weights as portable JSON (no executable pickle)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "vanthex-weights-v1",
        "parameters": registry.state_dict(),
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


def load_weights(path: str | os.PathLike, registry: ParameterRegistry, *,
                 strict: bool = True) -> dict[str, object]:
    """Load a JSON weight file into an existing registry after schema validation."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("unable to read valid VANTHEX weight checkpoint") from exc
    if not isinstance(payload, dict) or payload.get("format") != "vanthex-weights-v1":
        raise ValueError("unsupported weight checkpoint format")
    parameters = payload.get("parameters")
    metadata = payload.get("metadata", {})
    if not isinstance(parameters, dict) or not isinstance(metadata, dict):
        raise ValueError("malformed weight checkpoint")
    registry.load_state_dict(parameters, strict=strict)
    return metadata
