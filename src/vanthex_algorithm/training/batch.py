"""Validated ragged-sequence batch layouts for inference scheduling.

This module defines the data contract for batch-aware model kernels. It does
not claim to execute a transformer batch: current attention is still
single-sequence and must be upgraded before shared batch execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .tensor import Tensor


@dataclass(frozen=True)
class SequenceBatch:
    """Right-padded token batch with explicit lengths, positions and masks."""
    token_ids: Tensor
    lengths: tuple[int, ...]
    position_ids: Tensor
    token_mask: tuple[bool, ...]
    pad_token_id: int

    def __post_init__(self) -> None:
        if self.token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, padded_width]")
        batch, width = self.token_ids.shape
        if batch < 1 or width < 1 or len(self.lengths) != batch:
            raise ValueError("batch dimensions and lengths must be non-empty and aligned")
        if self.position_ids.shape != self.token_ids.shape:
            raise ValueError("position_ids must match token_ids shape")
        if len(self.token_mask) != batch * width:
            raise ValueError("token_mask must contain one flag per padded token")
        if any(not isinstance(length, int) or isinstance(length, bool)
               or length < 1 or length > width for length in self.lengths):
            raise ValueError("each sequence length must be within padded width")
        expected = tuple(col < self.lengths[row]
                         for row in range(batch) for col in range(width))
        if tuple(self.token_mask) != expected:
            raise ValueError("token_mask must describe right-padding exactly")
        expected_positions = tuple(
            col if col < self.lengths[row] else 0
            for row in range(batch) for col in range(width)
        )
        if self.position_ids.data != tuple(float(x) for x in expected_positions):
            raise ValueError("position_ids must restart per sequence and zero padding")

    @property
    def batch_size(self) -> int:
        return self.token_ids.shape[0]

    @property
    def padded_width(self) -> int:
        return self.token_ids.shape[1]

    @property
    def total_tokens(self) -> int:
        return sum(self.lengths)

    @property
    def padding_tokens(self) -> int:
        return self.batch_size * self.padded_width - self.total_tokens

    @classmethod
    def from_sequences(
        cls, sequences: Iterable[Sequence[int]], *, pad_token_id: int = 0,
        pad_to_multiple_of: int = 1,
    ) -> "SequenceBatch":
        rows = tuple(tuple(row) for row in sequences)
        if not rows or any(not row for row in rows):
            raise ValueError("sequences must contain at least one non-empty row")
        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool):
            raise ValueError("pad_token_id must be an integer")
        if (not isinstance(pad_to_multiple_of, int)
                or isinstance(pad_to_multiple_of, bool) or pad_to_multiple_of < 1):
            raise ValueError("pad_to_multiple_of must be a positive integer")
        for row in rows:
            if any(not isinstance(token, int) or isinstance(token, bool) or token < 0
                   for token in row):
                raise ValueError("token IDs must be non-negative integers")
        lengths = tuple(len(row) for row in rows)
        longest = max(lengths)
        width = ((longest + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        tokens, positions, mask = [], [], []
        for row, length in zip(rows, lengths):
            tokens.extend(row)
            tokens.extend((pad_token_id,) * (width - length))
            positions.extend(range(length))
            positions.extend((0,) * (width - length))
            mask.extend((True,) * length)
            mask.extend((False,) * (width - length))
        return cls(
            Tensor(tuple(float(x) for x in tokens), (len(rows), width)),
            lengths,
            Tensor(tuple(float(x) for x in positions), (len(rows), width)),
            tuple(mask),
            pad_token_id,
        )


@dataclass(frozen=True)
class DecodeBatch:
    """One decode iteration for active requests with independent positions."""
    token_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    request_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        size = len(self.token_ids)
        if size < 1 or len(self.position_ids) != size or len(self.request_ids) != size:
            raise ValueError("decode batch fields must have the same non-zero length")
        if len(set(self.request_ids)) != size:
            raise ValueError("request_ids must be unique within a decode batch")
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
               for value in self.token_ids + self.position_ids):
            raise ValueError("token and position IDs must be non-negative integers")
        if any(not isinstance(value, str) or not value for value in self.request_ids):
            raise ValueError("request_ids must be non-empty strings")

    @property
    def batch_size(self) -> int:
        return len(self.token_ids)

    @classmethod
    def from_active(cls, requests: Iterable[tuple[str, int, int]]) -> "DecodeBatch":
        """Build a decode microbatch from (request_id, next_token, position)."""
        rows = tuple(requests)
        if not rows:
            raise ValueError("at least one active request is required")
        if any(not isinstance(row, (tuple, list)) or len(row) != 3 for row in rows):
            raise ValueError("each request must be (request_id, token_id, position_id)")
        return cls(
            tuple(row[1] for row in rows),
            tuple(row[2] for row in rows),
            tuple(row[0] for row in rows),
        )
