"""Split a verified checkpoint into bounded, independently verifiable batches.

No network transfer is performed. Keep all parts and the manifest together.
Restore into a new directory only, and recheck the checkpoint's own SHA256SUMS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import tempfile
from pathlib import Path

CHUNK = 1 << 20


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_checkpoint(root: Path) -> list[Path]:
    root = root.resolve()
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise ValueError("Missing checkpoint SHA256SUMS")
    files = []
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        h, name = line.split(maxsplit=1)
        if not re.fullmatch("[0-9a-f]{64}", h) or Path(name).name != name or name in (".", "..", "SHA256SUMS") or name in seen:
            raise ValueError("Invalid or duplicate manifest path")
        p = root / name
        if not p.is_file() or p.is_symlink() or digest(p) != h:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
        files.append(p)
        seen.add(name)
    actual = {p.name for p in root.iterdir()}
    if actual != seen | {"SHA256SUMS"}:
        raise ValueError("Checkpoint contains unverified entries")
    return sorted(files + [manifest])


def split_checkpoint(source: Path, out: Path, part_bytes: int = 16 << 20) -> dict:
    if not CHUNK <= part_bytes <= 96_000_000:
        raise ValueError("Part size must be between 1 MiB and 96 MB")
    files = verify_checkpoint(source)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        archive = Path(tmp) / "checkpoint.tar"
        with tarfile.open(archive, "w") as tf:
            for p in files:
                tf.add(p, arcname=p.name, recursive=False)
        records = []
        with archive.open("rb") as f:
            while data := f.read(part_bytes):
                name = f"checkpoint.part-{len(records)+1:04d}.bin"
                p = out / name
                p.write_bytes(data)
                records.append({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        result = {"format": "vanthex-checkpoint-batches-v1", "archive_size": archive.stat().st_size,
                  "archive_sha256": digest(archive), "part_bytes": part_bytes,
                  "checkpoint_index_sha256": digest(source / "model.safetensors.index.json"),
                  "parts": records}
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def restore_checkpoint(parts: Path, dest: Path) -> str:
    if dest.exists():
        raise FileExistsError(dest)
    m = json.loads((parts / "manifest.json").read_text(encoding="utf-8"))
    if m.get("format") != "vanthex-checkpoint-batches-v1" or not m.get("parts"):
        raise ValueError("Unrecognized batch manifest")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        archive = root / "checkpoint.tar"
        with archive.open("wb") as f:
            for i, rec in enumerate(m["parts"], 1):
                name = f"checkpoint.part-{i:04d}.bin"
                if rec["name"] != name:
                    raise ValueError("Unexpected part name/order")
                p = parts / name
                if p.is_symlink() or p.stat().st_size != rec["size"] or digest(p) != rec["sha256"]:
                    raise ValueError(f"Part verification failed: {name}")
                with p.open("rb") as src:
                    while data := src.read(CHUNK):
                        f.write(data)
        if archive.stat().st_size != m["archive_size"] or digest(archive) != m["archive_sha256"]:
            raise ValueError("Archive verification failed")
        extracted = root / "verified"
        extracted.mkdir()
        with tarfile.open(archive, "r") as tf:
            members = tf.getmembers()
            names = [p.name for p in members]
            if len(set(names)) != len(names) or any(not p.isfile() or Path(p.name).name != p.name for p in members):
                raise ValueError("Unsafe archive entry")
            tf.extractall(extracted, filter="data")
        verify_checkpoint(extracted)
        idx = digest(extracted / "model.safetensors.index.json")
        if idx != m["checkpoint_index_sha256"]:
            raise ValueError("Restored model index checksum mismatch")
        extracted.rename(dest)
    return idx


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    s = subs.add_parser("split")
    s.add_argument("source", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--part-mib", type=int, default=16)
    r = subs.add_parser("restore")
    r.add_argument("parts", type=Path)
    r.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.cmd == "split":
        result = split_checkpoint(args.source, args.out, args.part_mib << 20)
        print(json.dumps({"parts": len(result["parts"]), "bytes": result["archive_size"],
                          "sha256": result["archive_sha256"]}))
    else:
        print("Restored checkpoint index SHA256:", restore_checkpoint(args.parts, args.out))
