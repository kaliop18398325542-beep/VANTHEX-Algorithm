"""Train the VANTHEX causal model from a UTF-8 corpus and initialized weights."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from .dataset import SequenceDataset, SequenceSampler, iter_dataset_batches, split_text_corpus
from .model_profile import SequenceModelDimensions, sequence_parameter_layout
from .profiles import MODEL_PROFILES, get_model_profile
from .safetensors_io import save_safetensors_sharded_f16
from .torch_checkpoint import save_torch_training_checkpoint
from .torch_trainer import (
    TorchSequenceTrainer,
    evaluate_torch_sequence_epoch,
    train_torch_sequence_epoch,
)
from .torch_weight_backend import build_torch_sequence_foundation, load_torch_safetensors_checkpoint


def _dimensions(profile: str = "700mb") -> SequenceModelDimensions:
    """Resolve training dimensions from the shared CLI profile registry."""
    return get_model_profile(profile)


def _export_model_weights(model, dimensions, directory: Path, *, shard_bytes: int):
    def tensor_values(tensor, chunk_values: int = 8192):
        flat = tensor.detach().reshape(-1)
        for offset in range(0, flat.numel(), chunk_values):
            yield from flat[offset:offset + chunk_values].to(
                device="cpu", dtype=__import__("torch").float16
            ).tolist()

    tensors = {
        spec.name: (tensor_values(model.parameter(spec.name)), spec.shape)
        for spec in sequence_parameter_layout(dimensions)
    }
    return save_safetensors_sharded_f16(
        directory,
        tensors,
        max_shard_bytes=shard_bytes,
        metadata={
            "format": "vanthex-trained-weights-v1",
            "trained": "true",
            "tokenizer": "utf8-byte-v1",
        },
    )


def train_text_corpus(
    corpus_path: str | Path,
    weights_directory: str | Path,
    output_directory: str | Path,
    *,
    dimensions: SequenceModelDimensions | None = None,
    sequence_length: int = 256,
    batch_size: int = 1,
    epochs: int = 1,
    accumulation_steps: int = 1,
    learning_rate: float = 1e-4,
    validation_fraction: float = 0.05,
    seed: int = 20261219,
    device: str = "auto",
    use_bfloat16: bool = True,
    shard_bytes: int = 190_000_000,
) -> list[dict[str, object]]:
    """Run supervised next-byte language-model training and save each epoch.

    The tokenizer is a UTF-8 byte tokenizer. If the architecture vocabulary is
    larger than 259, the extra output IDs are reserved and excluded at inference.
    The exact tokenizer configuration is saved beside the trained checkpoint.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("training requires vanthex-algorithm[torch]") from exc
    from .tokenizer import ByteTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dims = dimensions or _dimensions()
    if not 1 <= sequence_length <= dims.max_sequence_length:
        raise ValueError("sequence_length must be within model capacity")
    if batch_size < 1 or epochs < 1 or accumulation_steps < 1:
        raise ValueError("batch_size, epochs, and accumulation_steps must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")

    text = Path(corpus_path).read_text(encoding="utf-8")
    train_text, validation_text = split_text_corpus(
        text, validation_fraction=validation_fraction
    )
    if dims.vocabulary_size < ByteTokenizer.VOCAB_SIZE:
        raise ValueError(
            f"model vocabulary must be at least {ByteTokenizer.VOCAB_SIZE} for UTF-8 byte training"
        )
    tokenizer = ByteTokenizer(vocabulary_size=dims.vocabulary_size)
    train_data = SequenceDataset.from_text(
        train_text, sequence_length, stride=sequence_length, tokenizer=tokenizer
    )
    validation_data = SequenceDataset.from_text(
        validation_text, sequence_length, stride=sequence_length, tokenizer=tokenizer
    )

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_directory = output / "tokenizer"
    tokenizer.save(tokenizer_directory / "tokenizer.json")
    weights = load_torch_safetensors_checkpoint(
        str(weights_directory), dims, device=device
    )
    model = build_torch_sequence_foundation(weights, dims)
    del weights
    # FP32 parameters/optimizer state are the conservative default for stable
    # AdamW updates; BF16 autocast reduces activation and matmul cost.
    model = model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.1
    )
    batches_per_epoch = math.ceil(len(train_data) / batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch / accumulation_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * updates_per_epoch)
    )
    trainer = TorchSequenceTrainer(
        model,
        optimizer,
        accumulation_steps=accumulation_steps,
        max_grad_norm=1.0,
        scheduler=scheduler,
        autocast_dtype=torch.bfloat16 if use_bfloat16 else None,
    )

    history = []
    for epoch in range(epochs):
        train_sampler = SequenceSampler(
            len(train_data), seed=seed, shuffle=True, epoch=epoch
        )
        train_metrics = train_torch_sequence_epoch(
            trainer,
            iter_dataset_batches(train_data, train_sampler, batch_size),
        )
        validation_sampler = SequenceSampler(
            len(validation_data), seed=seed, shuffle=False
        )
        validation_metrics = evaluate_torch_sequence_epoch(
            model,
            iter_dataset_batches(validation_data, validation_sampler, batch_size),
            autocast_dtype=torch.bfloat16 if use_bfloat16 else None,
        )
        step = trainer.optimizer_steps
        save_torch_training_checkpoint(
            output / "training-state.pt",
            model,
            optimizer,
            scheduler=scheduler,
            step=step,
            metadata={
                "epoch": str(epoch + 1),
                "train_fingerprint": train_data.fingerprint,
                "validation_fingerprint": validation_data.fingerprint,
                "tokenizer": "utf8-byte-v1",
            },
        )
        weights_path = output / f"weights-epoch-{epoch + 1:04d}"
        manifest = _export_model_weights(
            model, dims, weights_path, shard_bytes=shard_bytes
        )
        record = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "validation": validation_metrics,
            "optimizer_steps": step,
            "weights_directory": str(weights_path),
            "shards": len(manifest["shards"]),
        }
        history.append(record)
        print(record)
    return history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train VANTHEX 700MB causal model on a UTF-8 text corpus."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--profile", choices=tuple(MODEL_PROFILES), default="700mb",
        help="architecture profile; defaults to the 700mb training profile",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--no-bfloat16", action="store_true")
    args = parser.parse_args(argv)
    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    train_text_corpus(
        args.corpus,
        args.weights,
        args.output,
        dimensions=_dimensions(args.profile),
        device=device,
        epochs=args.epochs,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        use_bfloat16=not args.no_bfloat16,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
