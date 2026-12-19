"""Command-line train-from-scratch entry point for causal sequence models.

Run: python -m vanthex_algorithm.training.cli --corpus corpus.txt --output model.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import Adam, WarmupCosineScheduler
from .dataset import SequenceDataset, SequenceSampler, split_text_corpus
from .factory import create_sequence_foundation
from .loop import (
    evaluate_sequence, load_sequence_checkpoint, save_sequence_checkpoint,
    train_sequence_epoch,
)
from .sequence import sequence_parameter_registry
from .tokenizer import ByteTokenizer
from .checkpoint import save_weights


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a VANTHEX causal sequence model")
    parser.add_argument("--corpus", type=Path, required=True, help="UTF-8 training text file")
    parser.add_argument("--output", type=Path, required=True, help="trained model weights JSON")
    parser.add_argument("--checkpoint", type=Path, help="training-state JSON (default: OUTPUT.state.json)")
    parser.add_argument("--resume", action="store_true", help="resume from --checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--model-width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--feedforward-width", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--minimum-learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.epochs < 1:
        raise SystemExit("--epochs must be positive")
    if args.sequence_length < 1 or args.stride < 1:
        raise SystemExit("--sequence-length and --stride must be positive")
    if args.learning_rate <= 0 or args.minimum_learning_rate < 0:
        raise SystemExit("learning rates must be positive/non-negative")
    text = args.corpus.read_text(encoding="utf-8")
    train_text, validation_text = split_text_corpus(
        text, validation_fraction=args.validation_fraction
    )
    tokenizer = ByteTokenizer()
    tokenizer_path = Path(str(args.output) + ".tokenizer.json")
    tokenizer.save(tokenizer_path)
    train_data = SequenceDataset.from_text(
        train_text, args.sequence_length, stride=args.stride, tokenizer=tokenizer
    )
    validation_data = SequenceDataset.from_text(
        validation_text, args.sequence_length, stride=args.stride, tokenizer=tokenizer
    )

    model = create_sequence_foundation(
        vocabulary_size=tokenizer.VOCAB_SIZE,
        model_width=args.model_width,
        max_sequence_length=args.sequence_length,
        num_layers=args.layers,
        feedforward_width=args.feedforward_width,
        seed=args.seed,
        causal=True,
        num_heads=args.num_heads,
    )
    registry = sequence_parameter_registry(model)
    optimizer = Adam(learning_rate=args.learning_rate)
    sampler = SequenceSampler(len(train_data), seed=args.seed, shuffle=True)
    total_steps = args.epochs * len(train_data)
    warmup_steps = min(args.warmup_steps, total_steps - 1)
    scheduler = WarmupCosineScheduler(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        peak_lr=args.learning_rate,
        minimum_lr=args.minimum_learning_rate,
    )
    checkpoint = args.checkpoint or Path(str(args.output) + ".state.json")
    global_step = 0

    if args.resume:
        if not checkpoint.exists():
            raise SystemExit(f"checkpoint not found: {checkpoint}")
        state = load_sequence_checkpoint(
            checkpoint, registry, optimizer, sampler, scheduler=scheduler,
            dataset_fingerprint=train_data.fingerprint,
        )
        global_step = int(state["global_step"])

    while sampler.epoch < args.epochs:
        train_metrics = train_sequence_epoch(
            model, train_data, sampler, optimizer, scheduler=scheduler
        )
        global_step += int(train_metrics["samples"])
        validation_metrics = evaluate_sequence(model, validation_data)
        metadata = {
            "model_type": "vanthex-causal-sequence",
            "tokenizer_format": tokenizer.FORMAT,
            "seed": args.seed,
            "model_width": args.model_width,
            "num_layers": args.layers,
            "num_heads": args.num_heads,
            "feedforward_width": args.feedforward_width,
            "sequence_length": args.sequence_length,
            "stride": args.stride,
            "dataset_fingerprint": train_data.fingerprint,
            "epoch": sampler.epoch,
            "global_step": global_step,
            "train_loss": train_metrics["loss"],
            "validation_loss": validation_metrics["loss"],
            "weights_status": "trained_from_supplied_corpus",
        }
        save_sequence_checkpoint(
            checkpoint, registry, optimizer, sampler,
            global_step=global_step, scheduler=scheduler, metadata=metadata,
            dataset_fingerprint=train_data.fingerprint,
        )
        save_weights(args.output, registry, metadata=metadata)
        print(json.dumps({
            "epoch": sampler.epoch,
            "global_step": global_step,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": optimizer.learning_rate,
            "weights": str(args.output),
            "tokenizer": str(tokenizer_path),
            "checkpoint": str(checkpoint),
        }, ensure_ascii=False, sort_keys=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
