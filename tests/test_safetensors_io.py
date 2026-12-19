import hashlib
import struct

import pytest

from vanthex_algorithm.training.safetensors_io import SafeTensorFile, save_safetensors_f16


def test_safetensors_f16_roundtrip_streams_and_hashes(tmp_path):
    path = tmp_path / "weights.safetensors"
    digest = save_safetensors_f16(
        path,
        {
            "embedding": ((0.0, 1.0, -2.0, 0.5), (2, 2)),
            "bias": ((3.0, -4.0), (2,)),
        },
        metadata={"model": "unit-test", "precision": "FP16"},
    )
    expected = hashlib.sha256(
        struct.pack("<6e", 0.0, 1.0, -2.0, 0.5, 3.0, -4.0)
    ).hexdigest()
    assert digest == expected
    with SafeTensorFile(path) as checkpoint:
        assert checkpoint.metadata == {"model": "unit-test", "precision": "FP16"}
        assert checkpoint.tensors["embedding"]["shape"] == (2, 2)
        assert list(checkpoint.iter_tensor("embedding", chunk_values=2)) == [
            (0.0, 1.0), (-2.0, 0.5)
        ]
        assert checkpoint.tensor_sha256("bias") == hashlib.sha256(
            struct.pack("<2e", 3.0, -4.0)
        ).hexdigest()


def test_safetensors_writer_rejects_wrong_value_count_without_replacing_target(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="value count"):
        save_safetensors_f16(path, {"bad": ((1.0,), (2,))})
    assert path.read_bytes() == b"previous"


@pytest.mark.parametrize("values", [(float("nan"),), (float("inf"),), (1e100,)])
def test_safetensors_writer_rejects_non_finite_or_unrepresentable_values(tmp_path, values):
    with pytest.raises(ValueError):
        save_safetensors_f16(tmp_path / "bad.safetensors", {"bad": (values, (1,))})


def test_safetensors_reader_rejects_truncated_header(tmp_path):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="header prefix"):
        SafeTensorFile(path)


def test_safetensors_reader_rejects_unsupported_dtype(tmp_path):
    import json
    path = tmp_path / "unsupported.safetensors"
    header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    header += b" " * ((-len(header)) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))
    with pytest.raises(ValueError, match="only F16"):
        SafeTensorFile(path)


def test_safetensors_empty_tensor_map_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        save_safetensors_f16(tmp_path / "empty.safetensors", {})


def test_sharded_safetensors_writes_index_and_checksums(tmp_path):
    import json
    from vanthex_algorithm.training.safetensors_io import save_safetensors_sharded_f16

    manifest = save_safetensors_sharded_f16(
        tmp_path,
        {
            "a": ((1.0, 2.0), (2,)),
            "b": ((3.0, 4.0), (2,)),
            "c": ((5.0, 6.0), (2,)),
        },
        max_shard_bytes=4,
        metadata={"model": "shard-test"},
    )
    assert len(manifest["shards"]) == 3
    assert manifest["metadata"]["total_size"] == 12
    assert manifest["weight_map"] == {
        "a": "model-00001-of-00003.safetensors",
        "b": "model-00002-of-00003.safetensors",
        "c": "model-00003-of-00003.safetensors",
    }
    index = json.loads(
        (tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert index == manifest
    for shard in manifest["shards"]:
        path = tmp_path / shard["file"]
        assert path.exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == shard["sha256"]


def test_sharded_safetensors_rejects_invalid_shard_limit(tmp_path):
    from vanthex_algorithm.training.safetensors_io import save_safetensors_sharded_f16

    with pytest.raises(ValueError, match="max_shard_bytes"):
        save_safetensors_sharded_f16(
            tmp_path, {"x": ((1.0,), (1,))}, max_shard_bytes=0
        )


def test_sharded_safetensors_verifier_checks_manifest_and_files(tmp_path):
    import json
    from vanthex_algorithm.training.safetensors_io import (
        save_safetensors_sharded_f16, verify_safetensors_sharded_f16,
    )

    save_safetensors_sharded_f16(
        tmp_path,
        {"a": ((1.0, 2.0), (2,)), "b": ((3.0,), (1,))},
        max_shard_bytes=4,
    )
    manifest = verify_safetensors_sharded_f16(tmp_path)
    assert manifest["metadata"]["total_size"] == 6

    shard = tmp_path / manifest["shards"][0]["file"]
    shard.write_bytes(shard.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="checksum-mismatched"):
        verify_safetensors_sharded_f16(tmp_path)
