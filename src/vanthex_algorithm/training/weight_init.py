"""Deterministic, bounded-memory FP16 initialization for VANTHEX models.

This creates a reproducible *randomly initialized* checkpoint, not pretrained
knowledge. PyTorch or NumPy produces small initialization chunks; model
weights are written as sharded Safetensors without allocating the full model.
"""
from __future__ import annotations

import argparse
from itertools import repeat
from pathlib import Path

from .model_profile import SequenceModelDimensions, sequence_parameter_layout
from .profiles import MODEL_PROFILES, get_model_profile
from .parameter_layout import validate_safetensors_model_checkpoint
from .safetensors_io import F16ArrayChunks, save_safetensors_sharded_f16


def _initialized_values(spec, *, torch, generator, dimensions, chunk_values: int):
    name = spec.name
    count = spec.parameter_count
    if name.endswith(".gamma"):
        yield from repeat(1.0, count)
        return
    if name.endswith(".beta") or name.endswith(".bias"):
        yield from repeat(0.0, count)
        return

    # Keep residual branches well-scaled as depth grows. Other matrices and
    # embeddings use the conventional small normal initialization.
    residual_projection = (
        name.endswith(".attention.output.weight")
        or name.endswith(".feedforward_out.weight")
    )
    std = 0.02 / (2 * dimensions.num_layers) ** 0.5 if residual_projection else 0.02
    remaining = count
    while remaining:
        take = min(chunk_values, remaining)
        values = torch.randn(take, generator=generator, dtype=torch.float32)
        values.mul_(std)
        yield from values.tolist()
        remaining -= take


def _numpy_chunks(spec, rng, dimensions, chunk_values):
    import numpy as np

    remaining = spec.parameter_count
    residual = (spec.name.endswith(".attention.output.weight")
                or spec.name.endswith(".feedforward_out.weight"))
    std = 0.02 / (2 * dimensions.num_layers) ** 0.5 if residual else 0.02
    while remaining:
        take = min(chunk_values, remaining)
        if spec.name.endswith(".gamma"):
            values = np.ones(take, dtype=np.float32)
        elif spec.name.endswith((".beta", ".bias")):
            values = np.zeros(take, dtype=np.float32)
        else:
            values = rng.standard_normal(take, dtype=np.float32)
            values *= std
        yield values
        remaining -= take


def generate_safetensors_model_weights(
    directory: str | Path,
    dimensions: SequenceModelDimensions,
    *,
    seed: int = 20261219,
    max_shard_bytes: int = 190_000_000,
    chunk_values: int = 8192,
    backend: str = "torch",
) -> dict[str, object]:
    """Generate a deterministic FP16 checkpoint with bounded CPU memory."""
    if not isinstance(dimensions, SequenceModelDimensions):
        raise TypeError("dimensions must be SequenceModelDimensions")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(chunk_values, int) or isinstance(chunk_values, bool) or chunk_values < 1:
        raise ValueError("chunk_values must be a positive integer")
    layout = sequence_parameter_layout(dimensions)
    if backend == "numpy":
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("install vanthex-algorithm[weights]") from exc
        if not 0 <= seed < 2**64:
            raise ValueError("NumPy seed must be in [0, 2**64)")
        generator = np.random.Generator(np.random.PCG64(seed))
        tensors = {
            spec.name: (F16ArrayChunks(_numpy_chunks(spec, generator, dimensions, chunk_values)), spec.shape)
            for spec in layout
        }
        rng_version = np.__version__
    elif backend == "torch":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("install vanthex-algorithm[torch]") from exc
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        tensors = {
            spec.name: (_initialized_values(
                spec, torch=torch, generator=generator,
                dimensions=dimensions, chunk_values=chunk_values,
            ), spec.shape)
            for spec in layout
        }
        rng_version = str(torch.__version__)
    else:
        raise ValueError("backend must be 'numpy' or 'torch'")
    manifest = save_safetensors_sharded_f16(
        directory,
        tensors,
        max_shard_bytes=max_shard_bytes,
        metadata={
            "format": "vanthex-initialized-weights-v1",
            "initialization": "normal-0.02-residual-scaled-layernorm-identity",
            "seed": str(seed),
            "rng_backend": backend,
            "rng_version": rng_version,
            "chunk_values": str(chunk_values),
            "trained": "false",
        },
    )
    summary = validate_safetensors_model_checkpoint(directory, dimensions)
    return {**summary, "manifest": manifest, "seed": seed, "trained": False}


def _default_dimensions(profile: str = "base") -> SequenceModelDimensions:
    """Resolve dimensions through the shared profile registry."""
    return get_model_profile(profile)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic VANTHEX FP16 Safetensors initialization weights."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profile", choices=tuple(MODEL_PROFILES), default="base",
        help="canonical architecture profile (default: base)",
    )
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--shard-bytes", type=int, default=190_000_000)
    parser.add_argument("--chunk-values", type=int, default=8192)
    parser.add_argument("--backend", choices=("torch", "numpy"), default="torch")
    args = parser.parse_args(argv)
    result = generate_safetensors_model_weights(
        args.output,
        _default_dimensions(args.profile),
        seed=args.seed,
        max_shard_bytes=args.shard_bytes,
        chunk_values=args.chunk_values,
        backend=args.backend,
    )
    print(
        "validated initialization checkpoint: "
        f"{result['parameter_count']:,} parameters, "
        f"{result['weight_bytes']:,} FP16 bytes, "
        f"{result['shard_count']} shards; trained=false"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
