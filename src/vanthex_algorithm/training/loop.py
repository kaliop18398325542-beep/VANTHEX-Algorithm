"""Small training-loop helpers for causal sequence models."""
from __future__ import annotations

from .core import linear_warmup_cosine
from .dataset import SequenceDataset, SequenceSampler, iter_dataset_samples
from .sequence import SequenceFoundation, evaluate, train_epoch


def train_sequence_epoch(
    model: SequenceFoundation,
    dataset: SequenceDataset,
    sampler: SequenceSampler,
    optimizer,
) -> dict[str, float | int]:
    """Train one (possibly resumed) epoch and advance sampler state.

    The sampler cursor advances after each sample has been consumed by
    train_epoch. Once all samples are consumed, the epoch counter advances.
    """
    if not model.causal:
        raise ValueError("next-token training requires model.causal=True")
    if sampler.dataset_size != len(dataset):
        raise ValueError("sampler dataset size does not match dataset")
    if sampler.cursor >= sampler.dataset_size:
        raise ValueError("sampler is already at the end of its epoch")
    metrics = train_epoch(model, iter_dataset_samples(dataset, sampler), optimizer)
    sampler.finish_epoch()
    return metrics


def evaluate_sequence(
    model: SequenceFoundation, dataset: SequenceDataset
) -> dict[str, float | int]:
    """Evaluate a deterministic corpus window set without parameter updates."""
    samples = (dataset[index] for index in range(len(dataset)))
    return evaluate(model, samples)


__all__ = [
    "SequenceDataset", "SequenceSampler", "iter_dataset_samples",
    "train_sequence_epoch", "evaluate_sequence", "linear_warmup_cosine",
]
