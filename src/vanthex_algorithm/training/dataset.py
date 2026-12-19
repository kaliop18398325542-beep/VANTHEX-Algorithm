"""Deterministic next-token dataset and resumable single-sequence sampler."""
from __future__ import annotations

import hashlib
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from .tokenizer import ByteTokenizer


@dataclass(frozen=True)
class SequenceDataset:
    """Overlapping next-token windows encoded from one UTF-8 text corpus."""

    token_ids: tuple[int, ...]
    sequence_length: int
    stride: int = 1

    def __post_init__(self):
        if not isinstance(self.sequence_length, int) or self.sequence_length < 1:
            raise ValueError("sequence_length must be a positive integer")
        if not isinstance(self.stride, int) or self.stride < 1:
            raise ValueError("stride must be a positive integer")
        if len(self.token_ids) < self.sequence_length + 1:
            raise ValueError("corpus must contain at least sequence_length + 1 tokens")
        if any(not isinstance(token, int) or isinstance(token, bool) or token < 0
               for token in self.token_ids):
            raise ValueError("token_ids must be non-negative integers")

    @classmethod
    def from_text(
        cls,
        text: str,
        sequence_length: int,
        *,
        stride: int = 1,
        tokenizer: ByteTokenizer | None = None,
    ) -> "SequenceDataset":
        encoder = tokenizer or ByteTokenizer()
        return cls(tuple(encoder.encode(text)), sequence_length, stride)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        sequence_length: int,
        *,
        stride: int = 1,
        tokenizer: ByteTokenizer | None = None,
        encoding: str = "utf-8",
    ) -> "SequenceDataset":
        """Load a complete text file into memory and create next-token windows."""
        text = Path(path).read_text(encoding=encoding)
        return cls.from_text(
            text, sequence_length, stride=stride, tokenizer=tokenizer
        )

    @property
    def fingerprint(self) -> str:
        """SHA-256 identity of token content and windowing configuration."""
        digest = hashlib.sha256()
        digest.update(struct.pack(">II", self.sequence_length, self.stride))
        for token in self.token_ids:
            digest.update(token.to_bytes(4, "big", signed=False))
        return digest.hexdigest()

    def __len__(self) -> int:
        return 1 + (len(self.token_ids) - self.sequence_length - 1) // self.stride

    def __getitem__(self, index: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("dataset index must be an integer")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.stride
        inputs = self.token_ids[start:start + self.sequence_length]
        targets = self.token_ids[start + 1:start + self.sequence_length + 1]
        return inputs, targets


def split_text_corpus(
    text: str, *, validation_fraction: float = 0.1
) -> tuple[str, str]:
    """Deterministically split text by character boundary into train/validation."""
    import math

    if not isinstance(text, str) or len(text) < 2:
        raise ValueError("text corpus must contain at least two characters")
    if (not isinstance(validation_fraction, (int, float)) or
            isinstance(validation_fraction, bool) or
            not math.isfinite(float(validation_fraction)) or
            not 0.0 < float(validation_fraction) < 1.0):
        raise ValueError("validation_fraction must be finite and between zero and one")
    split_at = int(len(text) * (1.0 - float(validation_fraction)))
    split_at = min(len(text) - 1, max(1, split_at))
    return text[:split_at], text[split_at:]


class SequenceSampler:
    """Deterministic epoch ordering with a resumable sample cursor."""

    FORMAT = "vanthex-sequence-sampler-v1"

    def __init__(
        self,
        dataset_size: int,
        *,
        seed: int = 0,
        shuffle: bool = True,
        epoch: int = 0,
        cursor: int = 0,
    ):
        if not isinstance(dataset_size, int) or dataset_size < 1:
            raise ValueError("dataset_size must be a positive integer")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if not isinstance(cursor, int) or not 0 <= cursor <= dataset_size:
            raise ValueError("cursor must be between zero and dataset_size")
        self.dataset_size = dataset_size
        self.seed = seed
        self.shuffle = bool(shuffle)
        self.epoch = epoch
        self.cursor = cursor

    def _order(self) -> list[int]:
        indices = list(range(self.dataset_size))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(indices)
        return indices

    def iter_indices(self) -> Iterator[int]:
        order = self._order()
        while self.cursor < self.dataset_size:
            index = order[self.cursor]
            yield index
            # Advance only when the consumer requests the next item, i.e. after
            # it has finished processing the previously yielded sample.
            self.cursor += 1

    def finish_epoch(self) -> None:
        if self.cursor != self.dataset_size:
            raise RuntimeError("cannot finish an epoch before consuming all samples")
        self.epoch += 1
        self.cursor = 0

    def state_dict(self) -> dict:
        return {
            "format": self.FORMAT,
            "dataset_size": self.dataset_size,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "epoch": self.epoch,
            "cursor": self.cursor,
        }

    def load_state_dict(self, state: dict) -> None:
        expected_keys = {
            "format", "dataset_size", "seed", "shuffle", "epoch", "cursor"
        }
        if not isinstance(state, dict) or set(state) != expected_keys:
            raise ValueError("invalid sequence sampler state fields")
        if state["format"] != self.FORMAT:
            raise ValueError("unsupported sequence sampler state format")
        if state["dataset_size"] != self.dataset_size:
            raise ValueError("sampler dataset size does not match current dataset")
        replacement = SequenceSampler(
            self.dataset_size,
            seed=state["seed"],
            shuffle=state["shuffle"],
            epoch=state["epoch"],
            cursor=state["cursor"],
        )
        self.seed = replacement.seed
        self.shuffle = replacement.shuffle
        self.epoch = replacement.epoch
        self.cursor = replacement.cursor


def iter_dataset_samples(
    dataset: SequenceDataset, sampler: SequenceSampler
) -> Iterator[tuple[Sequence[int], Sequence[int]]]:
    if sampler.dataset_size != len(dataset):
        raise ValueError("sampler dataset size does not match dataset")
    for index in sampler.iter_indices():
        yield dataset[index]


def iter_dataset_batches(
    dataset: SequenceDataset,
    sampler: SequenceSampler,
    batch_size: int,
    *,
    drop_last: bool = False,
) -> Iterator[tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]]:
    """Yield deterministic next-token mini-batches without a Torch dependency.

    The sampler cursor advances as samples are consumed, so its state can be
    checkpointed between yielded batches. The final short batch is retained
    unless drop_last is true. Each sample contains aligned input/target
    windows shifted by exactly one token.
    """
    if not isinstance(dataset, SequenceDataset):
        raise TypeError("dataset must be a SequenceDataset")
    if not isinstance(sampler, SequenceSampler):
        raise TypeError("sampler must be a SequenceSampler")
    if sampler.dataset_size != len(dataset):
        raise ValueError("sampler dataset size does not match dataset")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(drop_last, bool):
        raise TypeError("drop_last must be a bool")

    inputs: list[tuple[int, ...]] = []
    targets: list[tuple[int, ...]] = []
    for input_ids, target_ids in iter_dataset_samples(dataset, sampler):
        inputs.append(tuple(input_ids))
        targets.append(tuple(target_ids))
        if len(inputs) == batch_size:
            yield tuple(inputs), tuple(targets)
            inputs, targets = [], []
    if inputs and not drop_last:
        yield tuple(inputs), tuple(targets)
