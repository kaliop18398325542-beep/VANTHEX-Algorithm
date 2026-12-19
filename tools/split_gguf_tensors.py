"""Split supported F32 and Q8_0 tensors from a GGUF file into raw files in a ZIP."""
import argparse
import hashlib
import json
import math
import re
import struct
import zipfile
from pathlib import Path


def read_string(data, pos):
    size = struct.unpack_from("<Q", data, pos)[0]
    pos += 8
    return data[pos:pos + size].decode("utf-8"), pos + size


def read_value(data, pos, kind):
    formats = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4),
        10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
    }
    if kind in formats:
        fmt, size = formats[kind]
        return struct.unpack_from(fmt, data, pos)[0], pos + size
    if kind == 7:
        return bool(data[pos]), pos + 1
    if kind == 8:
        return read_string(data, pos)
    if kind == 9:
        item_type = struct.unpack_from("<I", data, pos)[0]
        count = struct.unpack_from("<Q", data, pos + 4)[0]
        pos += 12
        values = []
        for _ in range(count):
            value, pos = read_value(data, pos, item_type)
            values.append(value)
        return values, pos
    raise ValueError(f"Unsupported GGUF metadata type: {kind}")


def tensor_nbytes(shape, ggml_type):
    elements = math.prod(shape)
    if ggml_type == 0:  # F32
        return elements * 4
    if ggml_type == 8:  # Q8_0: 32 values per 34-byte block
        if elements % 32:
            raise ValueError(f"Q8_0 tensor element count is not block-aligned: {shape}")
        return (elements // 32) * 34
    raise ValueError(f"Unsupported tensor type id {ggml_type}; extend the size table safely")


def split(input_path, output_path):
    data = Path(input_path).read_bytes()
    if data[:4] != b"GGUF":
        raise ValueError("input is not a GGUF file")
    version, tensor_count, metadata_count = struct.unpack_from("<IQQ", data, 4)
    pos = 24
    metadata = {}
    for _ in range(metadata_count):
        key, pos = read_string(data, pos)
        kind = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        value, pos = read_value(data, pos, kind)
        metadata[key] = value

    infos = []
    for _ in range(tensor_count):
        name, pos = read_string(data, pos)
        ndim = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        shape = list(struct.unpack_from("<" + "Q" * ndim, data, pos))
        pos += 8 * ndim
        kind = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        offset = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        infos.append((name, shape, kind, offset))

    alignment = int(metadata.get("general.alignment", 32))
    data_start = (pos + alignment - 1) // alignment * alignment
    manifest = {
        "source": str(input_path),
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "gguf_version": version,
        "tensor_count": tensor_count,
        "metadata": {k: v for k, v in metadata.items()
                     if not isinstance(v, list)},
        "tensors": [],
    }
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, shape, kind, offset in infos:
            size = tensor_nbytes(shape, kind)
            start = data_start + offset
            end = start + size
            if end > len(data):
                raise ValueError(f"tensor exceeds source file: {name}")
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
            member = f"tensors/{safe_name}.bin"
            archive.writestr(member, data[start:end])
            manifest["tensors"].append({
                "name": name, "shape": shape, "gguf_type_id": kind,
                "bytes": size, "relative_offset": offset, "archive_path": member,
            })
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"wrote {len(infos)} tensors to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_gguf")
    parser.add_argument("output_zip")
    args = parser.parse_args()
    split(args.input_gguf, args.output_zip)


if __name__ == "__main__":
    main()
