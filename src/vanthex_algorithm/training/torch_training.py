"""Epoch-level PyTorch sequence training orchestration with resumable data state."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .dataset import SequenceDataset, SequenceSampler, iter_dataset_batches
from .torch_checkpoint import load_torch_training_checkpoint, save_torch_training_checkpoint
from .torch_trainer import (
    TorchSequenceTrainer,
    evaluate_torch_sequence_epoch,
    train_torch_sequence_epoch,
)


def fit_torch_sequence(
    model,
    train_dataset: SequenceDataset,
    *,
    epochs: int,
    batch_size: int,
    optimizer,
    trainer: TorchSequenceTrainer,
    validation_dataset: SequenceDataset | None = None,
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    seed: int = 17,
    drop_last: bool = False,
    checkpoint_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train epochs, evaluate validation data, and checkpoint at epoch boundaries.

    Resume validates dataset/configuration fingerprints before mutating the
    live model or optimizer. Checkpoints persist the sampler cursor after a
    completed epoch, so resume starts at the next deterministic epoch boundary.
    """
    if not isinstance(train_dataset, SequenceDataset):
        raise TypeError("train_dataset must be a SequenceDataset")
    if validation_dataset is not None and not isinstance(validation_dataset, SequenceDataset):
        raise TypeError("validation_dataset must be a SequenceDataset or None")
    if not isinstance(trainer, TorchSequenceTrainer):
        raise TypeError("trainer must be a TorchSequenceTrainer")
    if trainer.model is not model or trainer.optimizer is not optimizer:
        raise ValueError("trainer must own the supplied model and optimizer")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(drop_last, bool):
        raise TypeError("drop_last must be a boolean")
    if checkpoint_metadata is not None and not isinstance(checkpoint_metadata, dict):
        raise TypeError("checkpoint_metadata must be a dictionary or None")
    if checkpoint_metadata is not None and any(not isinstance(key, str) for key in checkpoint_metadata):
        raise TypeError("checkpoint_metadata keys must be strings")
    reserved_metadata = {
        "training_format", "train_dataset_fingerprint", "validation_dataset_fingerprint",
        "batch_size", "drop_last", "seed", "sampler_state", "history",
    }
    if checkpoint_metadata and reserved_metadata.intersection(checkpoint_metadata):
        raise ValueError("checkpoint_metadata cannot override reserved training metadata")
    if trainer.micro_steps:
        raise RuntimeError("fit_torch_sequence requires an empty gradient-accumulation window")

    static_metadata = {
        "training_format": "vanthex-torch-sequence-fit-v1",
        "train_dataset_fingerprint": train_dataset.fingerprint,
        "validation_dataset_fingerprint": (
            validation_dataset.fingerprint if validation_dataset is not None else None
        ),
        "batch_size": batch_size,
        "drop_last": drop_last,
        "seed": seed,
        **(checkpoint_metadata or {}),
    }
    sampler = SequenceSampler(len(train_dataset), seed=seed, shuffle=True)
    history: list[dict[str, Any]] = []

    if resume_from is not None:
        restored = load_torch_training_checkpoint(
            resume_from,
            model,
            optimizer,
            scheduler=trainer.scheduler,
            expected_metadata=static_metadata,
        )
        metadata = restored["metadata"]
        if "sampler_state" not in metadata or "history" not in metadata:
            raise ValueError("fit checkpoint is missing sampler/history state")
        sampler.load_state_dict(metadata["sampler_state"])
        if sampler.cursor != 0:
            raise ValueError("fit checkpoint must be saved at an epoch boundary")
        if not isinstance(metadata["history"], list):
            raise ValueError("fit checkpoint history must be a list")
        history = list(metadata["history"])
        trainer.optimizer_steps = restored["step"]

    for _ in range(epochs):
        train_metrics = train_torch_sequence_epoch(
            trainer,
            iter_dataset_batches(
                train_dataset, sampler, batch_size, drop_last=drop_last
            ),
        )
        sampler.finish_epoch()

        validation_metrics = None
        if validation_dataset is not None:
            validation_sampler = SequenceSampler(
                len(validation_dataset), seed=seed, shuffle=False
            )
            validation_metrics = evaluate_torch_sequence_epoch(
                model,
                iter_dataset_batches(
                    validation_dataset, validation_sampler, batch_size, drop_last=False
                ),
                autocast_dtype=trainer.autocast_dtype,
            )

        epoch_record = {
            "epoch": sampler.epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(epoch_record)

        if checkpoint_path is not None:
            metadata = {
                **static_metadata,
                "sampler_state": sampler.state_dict(),
                "history": history,
            }
            save_torch_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler=trainer.scheduler,
                step=trainer.optimizer_steps,
                metadata=metadata,
            )

    return {
        "epochs_completed": len(history),
        "current_epoch": sampler.epoch,
        "optimizer_steps": trainer.optimizer_steps,
        "history": history,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
    }
