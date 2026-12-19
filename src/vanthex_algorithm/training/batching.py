"""Deterministic mini-batch index sampling without a dataset dependency."""
from __future__ import annotations
import math
import random
from collections.abc import Iterator

class MiniBatchSampler:
    """Yield index batches; each epoch uses a reproducible seed+epoch shuffle."""
    def __init__(self, dataset_size: int, batch_size: int, *, shuffle: bool = True,
                 seed: int = 0, drop_last: bool = False) -> None:
        if not isinstance(dataset_size, int) or isinstance(dataset_size, bool) or dataset_size <= 0:
            raise ValueError("dataset_size must be a positive integer")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        self.dataset_size, self.batch_size = dataset_size, batch_size
        self.shuffle, self.seed, self.drop_last = bool(shuffle), seed, bool(drop_last)
        self.epoch = 0

    def __len__(self) -> int:
        return self.dataset_size // self.batch_size if self.drop_last else math.ceil(self.dataset_size / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        indices = list(range(self.dataset_size))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(indices)
        self.epoch += 1
        for start in range(0, self.dataset_size, self.batch_size):
            batch = indices[start:start + self.batch_size]
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch

    def state_dict(self) -> dict[str, int | bool]:
        return {"dataset_size": self.dataset_size, "batch_size": self.batch_size,
                "shuffle": self.shuffle, "seed": self.seed, "drop_last": self.drop_last,
                "epoch": self.epoch}

    def load_state_dict(self, state: dict[str, object]) -> None:
        expected = (self.dataset_size, self.batch_size, self.shuffle, self.seed, self.drop_last)
        actual = (state.get("dataset_size"), state.get("batch_size"), state.get("shuffle"),
                  state.get("seed"), state.get("drop_last"))
        if actual != expected:
            raise ValueError("sampler state configuration does not match this sampler")
        epoch = state.get("epoch")
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise ValueError("sampler epoch must be a non-negative integer")
        self.epoch = epoch
