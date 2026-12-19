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


class F16ArrayChunks:
    """Explicit opt-in to bounded NumPy array serialization."""
    def __init__(self, chunks):
        self.chunks = chunks


def _pack_array_chunks(values, expected, stream, digest):
    import numpy as np

    count = 0
    for chunk in values.chunks:
        array = np.asarray(chunk)
        if array.ndim != 1 or array.dtype.kind != "f":
            raise ValueError("FP16 array chunks must be one-dimensional floats")
        count += array.size
        if count > expected:
            raise ValueError("tensor contains more values than its declared shape")
        with np.errstate(over="ignore", invalid="ignore"):
            encoded = array.astype("<f2", copy=False)
        if not np.isfinite(encoded).all():
            raise ValueError("tensor value cannot be represented as finite FP16")
        raw = encoded.tobytes(order="C")
        stream.write(raw)
        digest.update(raw)
    if count != expected:
        raise ValueError("tensor value count does not match declared shape")


def _pack_f16(values: Iterable[float], expected: int, stream, digest) -> None:
    if isinstance(values, F16ArrayChunks):
        _pack_array_chunks(values, expected, stream, digest)
        return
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


def verify_safetensors_sharded_f16(directory: str | os.PathLike) -> dict[str, object]:
    """Verify a shard index, every shard checksum, and index-to-file mappings."""
    target = Path(directory)
    index_path = target / "model.safetensors.index.json"
    try:
        manifest = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("unable to read valid Safetensors shard index") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Safetensors shard index must be an object")
    metadata = manifest.get("metadata")
    weight_map = manifest.get("weight_map")
    shards = manifest.get("shards")
    if (not isinstance(metadata, dict) or not isinstance(weight_map, dict)
            or not isinstance(shards, list) or not shards):
        raise ValueError("malformed Safetensors shard index")
    if any(not isinstance(name, str) or not name or not isinstance(filename, str)
           for name, filename in weight_map.items()):
        raise ValueError("invalid weight_map entries")

    seen_names = set()
    known_files = set()
    total_size = 0
    for record in shards:
        if not isinstance(record, dict):
            raise ValueError("invalid shard record")
        filename = record.get("file")
        expected_hash = record.get("sha256")
        if (not isinstance(filename, str) or not filename
                or Path(filename).name != filename
                or not isinstance(expected_hash, str)
                or len(expected_hash) != 64):
            raise ValueError("invalid shard filename or checksum")
        if filename in known_files:
            raise ValueError("duplicate shard filename")
        known_files.add(filename)
        shard_path = target / filename
        if not shard_path.is_file() or _file_sha256(shard_path) != expected_hash:
            raise ValueError(f"missing or checksum-mismatched shard: {filename}")
        with SafeTensorFile(shard_path) as checkpoint:
            for name, spec in checkpoint.tensors.items():
                if name in seen_names:
                    raise ValueError(f"duplicate tensor across shards: {name}")
                if weight_map.get(name) != filename:
                    raise ValueError(f"weight_map mismatch for tensor: {name}")
                seen_names.add(name)
                total_size += (spec["data_offsets"][1] - spec["data_offsets"][0])
    if seen_names != set(weight_map):
        missing = sorted(set(weight_map) - seen_names)
        unexpected = sorted(seen_names - set(weight_map))
        raise ValueError(
            f"shard index tensor mismatch; missing={missing}, unexpected={unexpected}"
        )
    if metadata.get("total_size") != total_size:
        raise ValueError("shard index total_size does not match stored tensor data")
    if set(weight_map.values()) != known_files:
        raise ValueError("weight_map references unknown or unused shard files")
    return manifest
