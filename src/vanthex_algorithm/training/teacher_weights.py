"""Download a pinned Qwen teacher snapshot and audit tensor compatibility.

This tool intentionally never copies teacher tensors into the student model.
It downloads the real Safetensors files, inspects tensor names/shapes/dtypes,
and emits an auditable compatibility report before any transfer is attempted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

DEFAULT_TEACHER = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "2b01de6d1108f9b2b5e46a726aa678a359b6c03b"


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()



def classify_tensor(name: str) -> str:
    """Classify common Qwen2 tensor names into auditable functional groups."""
    key = name.lower()
    if "embed_tokens" in key or "wte" in key or "word_embeddings" in key:
        return "token_embeddings"
    if "lm_head" in key or "output_projection" in key:
        return "language_model_head"
    if "self_attn" in key or any(part in key for part in (".q_proj", ".k_proj", ".v_proj", ".o_proj")):
        return "attention"
    if ".mlp." in key or any(part in key for part in (".gate_proj", ".up_proj", ".down_proj")):
        return "feed_forward"
    if "norm" in key or "layernorm" in key:
        return "normalization"
    if "rotary_emb" in key or "position_embedding" in key or "position_embeddings" in key:
        return "position_encoding"
    if "bias" in key:
        return "bias"
    return "other"


def download_and_audit_teacher(
    output_directory: str | Path, *, revision: str = DEFAULT_REVISION,
    model_name: str = DEFAULT_TEACHER, cache_dir: str | Path | None = None,
) -> dict:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("revision must be an immutable 40-character commit SHA")
    try:
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("teacher weight audit requires: pip install 'vanthex-algorithm[teacher]'") from exc

    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    snapshot = Path(snapshot_download(
        repo_id=model_name,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir else None,
        local_dir=str(destination / "snapshot"),
        allow_patterns=[
            "config.json", "generation_config.json", "model.safetensors.index.json",
            "model-*.safetensors", "model.safetensors",
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "vocab.json", "merges.txt", "LICENSE", "README.md",
        ],
    ))
    config_path = snapshot / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError("pinned teacher snapshot has no config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen2" or config.get("architectures") != ["Qwen2ForCausalLM"]:
        raise ValueError("downloaded model architecture does not match the expected Qwen2 teacher")

    index_path = snapshot / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Safetensors index has no valid weight_map")
        shard_names = sorted(set(weight_map.values()))
    else:
        single = snapshot / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError("teacher snapshot contains no Safetensors weight file")
        shard_names = [single.name]
        weight_map = None

    tensors = []
    observed = {}
    for shard_name in shard_names:
        if Path(shard_name).name != shard_name or not shard_name.endswith(".safetensors"):
            raise ValueError("unsafe or invalid shard name in teacher index")
        shard_path = snapshot / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing teacher shard: {shard_name}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                view = handle.get_slice(key)
                shape = list(view.get_shape())
                dtype = str(view.get_dtype())
                if key in observed:
                    raise ValueError(f"duplicate tensor key across shards: {key}")
                observed[key] = {"shape": shape, "dtype": dtype, "shard": shard_name}
                tensors.append({"name": key, "shape": shape, "dtype": dtype, "shard": shard_name, "category": classify_tensor(key)})
    if weight_map is not None and set(weight_map) != set(observed):
        raise ValueError("Safetensors index weight_map does not match actual shard tensor keys")

    category_summary = {}\n    for item in tensors:\n        bucket = category_summary.setdefault(item["category"], {"tensor_count": 0, "parameter_count": 0})\n        bucket["tensor_count"] += 1\n        count = 1\n        for dimension in item["shape"]:\n            count *= dimension\n        bucket["parameter_count"] += count\n\n    # Exact name+shape matches are the only candidates for direct transfer.
    # Semantic equivalence still requires manual architecture validation.
    report = {
        "format": "vanthex-teacher-weight-audit-v1",
        "teacher_model": model_name,
        "teacher_revision": revision,
        "teacher_config": {
            key: config.get(key) for key in (
                "model_type", "architectures", "hidden_size", "intermediate_size",
                "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "vocab_size", "max_position_embeddings", "hidden_act",
                "tie_word_embeddings", "rope_theta", "rms_norm_eps", "torch_dtype",
            )
        },
        "snapshot_directory": str(snapshot),
        "shards": [
            {"file": name, "size_bytes": (snapshot / name).stat().st_size,
             "sha256": _sha256(snapshot / name)}
            for name in shard_names
        ],
        "tensor_count": len(tensors),\n        "tensor_categories": category_summary,
        "tensors": sorted(tensors, key=lambda item: item["name"]),
        "transfer_policy": "no automatic tensor transplant; exact shape is necessary but not sufficient",
        "student_profile": {
            "vocab_size": 32768, "model_width": 1280, "num_layers": 15,
            "num_heads": 20, "feedforward_width": 4096,
            "position_encoding": "learned_absolute", "normalization": "LayerNorm",
            "feedforward_activation": "ReLU", "attention": "multi_head_attention",
            "output_projection": "untied",
        },
        "architecture_differences": [
            "teacher hidden_size 896 vs student model_width 1280",
            "teacher layers 24 vs student layers 15",
            "teacher vocabulary 151936 vs student vocabulary 32768",
            "teacher GQA (14 query heads, 2 KV heads) vs student MHA (20 heads)",
            "teacher RoPE vs student learned absolute positions",
            "teacher RMSNorm vs student LayerNorm",
            "teacher SiLU/SwiGLU vs student ReLU feed-forward topology",
            "teacher tied embeddings vs student untied output projection",
        ],
        "direct_transfer": "rejected: incompatible global architecture and parameter dimensions",
        "recommended_transfer": "sequence-level knowledge distillation using teacher-generated text and the VANTHEX student tokenizer",
    }
    report_path = destination / "teacher_weight_audit.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    os.replace(temporary, report_path)
    return {
        "report": str(report_path), "snapshot": str(snapshot),
        "tensor_count": len(tensors), "shard_count": len(shard_names),
        "teacher_revision": revision, "report_sha256": _sha256(report_path),
        "direct_transfer": "rejected",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and inspect pinned teacher Safetensors.")
    parser.add_argument("--output", required=True, help="directory for downloaded snapshot and audit report")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--model", default=DEFAULT_TEACHER)
    parser.add_argument("--cache-dir")
    args = parser.parse_args(argv)
    print(json.dumps(download_and_audit_teacher(
        args.output, revision=args.revision, model_name=args.model, cache_dir=args.cache_dir,
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
