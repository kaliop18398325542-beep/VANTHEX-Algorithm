"""Small training-loop helpers for causal sequence models."""
from __future__ import annotations

from .core import WarmupCosineScheduler, linear_warmup_cosine
from .dataset import SequenceDataset, SequenceSampler, iter_dataset_samples
from pathlib import Path
import json

from .sequence import SequenceFoundation, evaluate, train_epoch
from .training_state import load_training_state, save_training_state


def train_sequence_epoch(
    model: SequenceFoundation,
    dataset: SequenceDataset,
    sampler: SequenceSampler,
    optimizer,
    scheduler: WarmupCosineScheduler | None = None,
    *,
    max_grad_norm: float | None = None,
) -> dict[str, float | int]:
    """Train one (possibly resumed) epoch and advance sampler state.

    The sampler cursor advances after each sample has been consumed by
    train_epoch. Once all samples are consumed, the epoch counter advances.
    """
    if not model.causal:
        raise ValueError("next-token training requires model.causal=True")
    if dataset.sequence_length > model.embedding.position_table.weight.shape[0]:
        raise ValueError("dataset sequence_length exceeds model position capacity")
    if max(dataset.token_ids) >= model.vocabulary_size:
        raise ValueError("dataset token ID exceeds model vocabulary size")
    if sampler.dataset_size != len(dataset):
        raise ValueError("sampler dataset size does not match dataset")
    if sampler.cursor >= sampler.dataset_size:
        raise ValueError("sampler is already at the end of its epoch")
    metrics = train_epoch(
        model, iter_dataset_samples(dataset, sampler), optimizer,
        scheduler=scheduler, max_grad_norm=max_grad_norm,
    )
    sampler.finish_epoch()
    return metrics


def evaluate_sequence(
    model: SequenceFoundation, dataset: SequenceDataset
) -> dict[str, float | int]:
    """Evaluate a deterministic corpus window set without parameter updates."""
    if not model.causal:
        raise ValueError("next-token evaluation requires model.causal=True")
    if dataset.sequence_length > model.embedding.position_table.weight.shape[0]:
        raise ValueError("dataset sequence_length exceeds model position capacity")
    if max(dataset.token_ids) >= model.vocabulary_size:
        raise ValueError("dataset token ID exceeds model vocabulary size")
    samples = (dataset[index] for index in range(len(dataset)))
    return evaluate(model, samples)


__all__ = [
    "SequenceDataset", "SequenceSampler", "iter_dataset_samples",
    "train_sequence_epoch", "evaluate_sequence", "linear_warmup_cosine",
    "save_sequence_checkpoint", "load_sequence_checkpoint",
]


def save_sequence_checkpoint(
    path,
    registry,
    optimizer,
    sampler: SequenceSampler,
    *,
    global_step: int,
    metadata: dict | None = None,
    scheduler: WarmupCosineScheduler | None = None,
    dataset_fingerprint: str | None = None,
) -> None:
    """Persist model/optimizer state together with deterministic sampler state."""
    details = dict(metadata or {})
    details["sequence_sampler"] = sampler.state_dict()
    if dataset_fingerprint is not None:
        details["dataset_fingerprint"] = dataset_fingerprint
    if scheduler is not None:
        details["sequence_scheduler"] = scheduler.state_dict()
    save_training_state(
        path, registry, optimizer, epoch=sampler.epoch,
        global_step=global_step, metadata=details,
    )


def load_sequence_checkpoint(
    path,
    registry,
    optimizer,
    sampler: SequenceSampler,
    scheduler: WarmupCosineScheduler | None = None,
    dataset_fingerprint: str | None = None,
) -> dict:
    """Validate sampler compatibility before restoring model and optimizer."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("unable to read sequence training checkpoint") from error
    metadata = payload.get("metadata") if isinstance(payload, dict) else None
    if not isinstance(metadata, dict) or "sequence_sampler" not in metadata:
        raise ValueError("checkpoint does not contain sequence sampler state")
    # Validate on a disposable sampler first so a mismatch cannot partially
    # restore model parameters or optimizer moments.
    probe = SequenceSampler(sampler.dataset_size)
    probe.load_state_dict(metadata["sequence_sampler"])
    if payload.get("epoch") != probe.epoch:
        raise ValueError("checkpoint epoch and sampler epoch do not match")
    saved_fingerprint = metadata.get("dataset_fingerprint")
    if saved_fingerprint is not None and saved_fingerprint != dataset_fingerprint:
        raise ValueError("checkpoint dataset fingerprint does not match current corpus")
    if dataset_fingerprint is not None and saved_fingerprint is None:
        raise ValueError("checkpoint does not contain a dataset fingerprint")
    has_scheduler = "sequence_scheduler" in metadata
    if has_scheduler != (scheduler is not None):
        raise ValueError("checkpoint scheduler state and supplied scheduler do not match")
    saved_learning_rate = None
    if scheduler is not None:
        scheduler_probe = WarmupCosineScheduler(
            scheduler.total_steps, scheduler.warmup_steps,
            scheduler.peak_lr, scheduler.minimum_lr,
        )
        scheduler_probe.load_state_dict(metadata["sequence_scheduler"])
        optimizer_state = payload.get("optimizer", {})
        saved_learning_rate = optimizer_state.get("learning_rate") if isinstance(optimizer_state, dict) else None
        if (not isinstance(saved_learning_rate, (int, float)) or
                isinstance(saved_learning_rate, bool) or saved_learning_rate <= 0):
            raise ValueError("checkpoint optimizer learning rate is invalid")
        if scheduler_probe.last_lr is not None and float(saved_learning_rate) != scheduler_probe.last_lr:
            raise ValueError("checkpoint optimizer rate does not match scheduler state")
    original_learning_rate = getattr(optimizer, "learning_rate", None)
    if saved_learning_rate is not None:
        optimizer.learning_rate = float(saved_learning_rate)
    try:
        restored = load_training_state(path, registry, optimizer)
    except Exception:
        if saved_learning_rate is not None:
            optimizer.learning_rate = original_learning_rate
        raise
    sampler.load_state_dict(metadata["sequence_sampler"])
    if scheduler is not None:
        scheduler.load_state_dict(metadata["sequence_scheduler"])
    return restored
