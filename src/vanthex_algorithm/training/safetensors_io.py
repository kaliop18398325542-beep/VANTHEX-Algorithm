"""Streaming Safetensors-compatible FP16 checkpoint I/O.

This module deliberately avoids loading an entire checkpoint into memory.
It supports the F16 dtype needed by the large-model profile.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from collections.abc import Iterable, Mapping, Iterator


_PREFIX = struct.Struct("<Q")
_F16 = struct.Struct("<e")
_CHUNK_VALUES = 8192


def _shape_tuple(shape) -> tuple[int, ...]:
    try:
        result = tuple(shape)
    except TypeError as exc:
        raise ValueError("shape must be an iterable of positive integers") from exc
    if not result or any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in result):
        raise ValueError("shape must contain positive integers")
    return result


def _element_count(shape: tuple[int, ...]) -> int:
    return math.prod(shape)


def _pack_f16(values: Iterable[float], expected: int, stream, digest) -> None:
    count = 0
    buffer = bytearray()
    for value in values:
        if count >= expected:
            raise ValueError("tensor contains more values than its declared shape")
        try:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("FP16 tensor values must be finite")
            packed = _F16.pack(number)
        except (TypeError, ValueError, OverflowError, struct.error) as exc:
            raise ValueError("tensor value cannot be represented as finite FP16") from exc
        buffer.extend(packed)
        count += 1
        if len(buffer) >= _CHUNK_VALUES * 2:
            stream.write(buffer)
            digest.update(buffer)
            buffer.clear()
    if count != expected:
        raise ValueError("tensor value count does not match declared shape")
    if buffer:
        stream.write(buffer)
        digest.update(buffer)


def save_safetensors_f16(
    path: str | os.PathLike,
    tensors: Mapping[str, tuple[Iterable[float], Iterable[int]]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> str:
    """Write named FP16 tensors atomically and return the data SHA-256."""
    if not isinstance(tensors, Mapping) or not tensors:
        raise ValueError("tensors must be a non-empty mapping")
    if metadata is not None and (
        not isinstance(metadata, Mapping)
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items())
    ):
        raise ValueError("metadata must map strings to strings")
    normalized = []
    offset = 0
    for name, item in tensors.items():
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError("tensor names must be non-empty strings other than __metadata__")
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each tensor entry must be a (values, shape) tuple")
        values, raw_shape = item
        shape = _shape_tuple(raw_shape)
        size = _element_count(shape) * 2
        normalized.append((name, values, shape, offset, offset + size))
        offset += size

    header = {
        name: {"dtype": "F16", "shape": list(shape), "data_offsets": [start, end]}
        for name, _, shape, start, end in normalized
    }
    if metadata:
        header["__metadata__"] = dict(metadata)
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    padding = (-len(encoded)) % 8
    encoded += b" " * padding

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    digest = hashlib.sha256()
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(target.parent), prefix="." + target.name + ".",
            suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(_PREFIX.pack(len(encoded)))
            stream.write(encoded)
            for _, values, shape, _, _ in normalized:
                _pack_f16(values, _element_count(shape), stream, digest)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return digest.hexdigest()


class SafeTensorFile:
    """Validated, seek-based reader for Safetensors F16 files."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._stream = self.path.open("rb")
        try:
            prefix = self._stream.read(_PREFIX.size)
            if len(prefix) != _PREFIX.size:
                raise ValueError("truncated Safetensors header prefix")
            header_size = _PREFIX.unpack(prefix)[0]
            file_size = self.path.stat().st_size
            if header_size == 0 or header_size > file_size - _PREFIX.size:
                raise ValueError("invalid Safetensors header size")
            raw = self._stream.read(header_size)
            if len(raw) != header_size:
                raise ValueError("truncated Safetensors header")
            try:
                header = json.loads(raw.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError("invalid Safetensors JSON header") from exc
            if not isinstance(header, dict):
                raise ValueError("Safetensors header must be an object")
            self.metadata = header.pop("__metadata__", {})
            if not isinstance(self.metadata, dict) or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in self.metadata.items()
            ):
                raise ValueError("invalid Safetensors metadata")
            self.data_start = _PREFIX.size + header_size
            data_size = file_size - self.data_start
            self.tensors = {}
            ranges = []
            for name, spec in header.items():
                if not isinstance(name, str) or not isinstance(spec, dict):
                    raise ValueError("invalid tensor entry in Safetensors header")
                if spec.get("dtype") != "F16":
                    raise ValueError("only F16 tensors are supported")
                shape = _shape_tuple(spec.get("shape", ()))
                offsets = spec.get("data_offsets")
                if (not isinstance(offsets, list) or len(offsets) != 2
                        or any(not isinstance(x, int) or isinstance(x, bool) for x in offsets)):
                    raise ValueError("invalid tensor data offsets")
                start, end = offsets
                expected = _element_count(shape) * 2
                if start < 0 or end < start or end - start != expected or end > data_size:
                    raise ValueError("tensor byte range does not match its shape")
                ranges.append((start, end, name))
                self.tensors[name] = {"shape": shape, "data_offsets": (start, end)}
            ranges.sort()
            if ranges and ranges[0][0] != 0:
                raise ValueError("tensor data must start at offset zero")
            for previous, current in zip(ranges, ranges[1:]):
                if previous[1] != current[0]:
                    raise ValueError("tensor data ranges overlap or contain gaps")
            if ranges and ranges[-1][1] != data_size:
                raise ValueError("unreferenced trailing tensor data")
            if not ranges and data_size:
                raise ValueError("tensor data exists without tensor entries")
        except Exception:
            self._stream.close()
            raise

    def close(self) -> None:
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def iter_tensor(self, name: str, *, chunk_values: int = _CHUNK_VALUES) -> Iterator[tuple[float, ...]]:
        """Yield decoded values in bounded chunks without materializing the tensor."""
        if name not in self.tensors:
            raise KeyError(name)
        if not isinstance(chunk_values, int) or isinstance(chunk_values, bool) or chunk_values <= 0:
            raise ValueError("chunk_values must be a positive integer")
        start, end = self.tensors[name]["data_offsets"]
        self._stream.seek(self.data_start + start)
        remaining = (end - start) // 2
        while remaining:
            count = min(remaining, chunk_values)
            raw = self._stream.read(count * 2)
            if len(raw) != count * 2:
                raise ValueError("truncated tensor data")
            yield tuple(value[0] for value in struct.iter_unpack("<e", raw))
            remaining -= count

    def tensor_sha256(self, name: str) -> str:
        """Hash the exact stored FP16 bytes for one tensor."""
        if name not in self.tensors:
            raise KeyError(name)
        start, end = self.tensors[name]["data_offsets"]
        self._stream.seek(self.data_start + start)
        digest = hashlib.sha256()
        remaining = end - start
        while remaining:
            raw = self._stream.read(min(1024 * 1024, remaining))
            if not raw:
                raise ValueError("truncated tensor data")
            digest.update(raw)
            remaining -= len(raw)
        return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def save_safetensors_sharded_f16(
    directory: str | os.PathLike,
    tensors: Mapping[str, tuple[Iterable[float], Iterable[int]]],
    *,
    max_shard_bytes: int = 190_000_000,
    metadata: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Write whole-tensor shards and a Safetensors-compatible index manifest.

    A tensor is never split across files. A single tensor larger than the
    requested limit is placed alone in an oversized shard.
    """
    if not isinstance(max_shard_bytes, int) or isinstance(max_shard_bytes, bool) or max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be a positive integer")
    if not isinstance(tensors, Mapping) or not tensors:
        raise ValueError("tensors must be a non-empty mapping")

    groups = []
    current = {}
    current_size = 0
    for name, item in tensors.items():
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError("tensor names must be non-empty strings other than __metadata__")
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each tensor entry must be a (values, shape) tuple")
        values, raw_shape = item
        shape = _shape_tuple(raw_shape)
        size = _element_count(shape) * 2
        if current and current_size + size > max_shard_bytes:
            groups.append(current)
            current = {}
            current_size = 0
        current[name] = (values, shape)
        current_size += size
    if current:
        groups.append(current)

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    shard_records = []
    shard_count = len(groups)
    staged_paths = []
    try:
        for index, group in enumerate(groups, start=1):
            filename = f"model-{index:05d}-of-{shard_count:05d}.safetensors"
            staged = target / ("." + filename + ".tmp")
            save_safetensors_f16(staged, group, metadata=metadata)
            staged_paths.append((staged, target / filename))
            for name in group:
                weight_map[name] = filename
            shard_records.append({
                "file": filename,
                "size_bytes": staged.stat().st_size,
                "sha256": _file_sha256(staged),
            })

        for staged, final_path in staged_paths:
            os.replace(staged, final_path)

        manifest = {
            "metadata": {
                "total_size": sum(
                    _element_count(_shape_tuple(item[1])) * 2
                    for item in tensors.values()
                )
            },
            "weight_map": weight_map,
            "shards": shard_records,
        }
        encoded = json.dumps(
            manifest, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
        index_path = target / "model.safetensors.index.json"
        temporary = target / ".model.safetensors.index.json.tmp"
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, index_path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return manifest
    finally:
        for staged, _ in staged_paths:
            if staged.exists():
                staged.unlink()
