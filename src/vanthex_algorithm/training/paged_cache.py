"""Paged, request-isolated KV storage primitives for inference serving.

This allocator is deliberately backend-neutral: each token slot stores opaque
per-token key/value payloads. Model-specific tensor packing is layered above it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any


@dataclass
class _SequencePages:
    page_ids: list[int] = field(default_factory=list)
    length: int = 0


class PagedKVCache:
    """Fixed-size page allocator with isolated sequence page tables.

    Pages are allocated lazily. A sequence owns its pages until release(); no
    implicit sharing or eviction occurs. Exhaustion is explicit and never
    silently evicts another request's state.
    """

    def __init__(self, *, page_size: int = 16, max_pages: int = 1024,
                 max_tokens_per_sequence: int = 8192) -> None:
        for name, value in (("page_size", page_size), ("max_pages", max_pages),
                           ("max_tokens_per_sequence", max_tokens_per_sequence)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.page_size = page_size
        self.max_pages = max_pages
        self.max_tokens_per_sequence = max_tokens_per_sequence
        self._lock = threading.RLock()
        self._free = list(range(max_pages - 1, -1, -1))
        self._pages: dict[int, list[tuple[Any, Any] | None]] = {}
        self._sequences: dict[str, _SequencePages] = {}

    def allocate_sequence(self, request_id: str) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        with self._lock:
            if request_id in self._sequences:
                raise ValueError(f"sequence already exists: {request_id}")
            self._sequences[request_id] = _SequencePages()

    def append(self, request_id: str, key: Any, value: Any) -> int:
        """Append one token's opaque K/V payload; return its absolute position."""
        with self._lock:
            sequence = self._require_sequence(request_id)
            if sequence.length >= self.max_tokens_per_sequence:
                raise OverflowError("sequence reached max_tokens_per_sequence")
            page_offset, slot = divmod(sequence.length, self.page_size)
            if page_offset == len(sequence.page_ids):
                if not self._free:
                    raise MemoryError("PagedKVCache has no free pages")
                page_id = self._free.pop()
                self._pages[page_id] = [None] * self.page_size
                sequence.page_ids.append(page_id)
            page_id = sequence.page_ids[page_offset]
            page = self._pages[page_id]
            if page[slot] is not None:
                raise RuntimeError("KV page slot unexpectedly occupied")
            page[slot] = (key, value)
            position = sequence.length
            sequence.length += 1
            return position

    def read(self, request_id: str, position: int) -> tuple[Any, Any]:
        with self._lock:
            sequence = self._require_sequence(request_id)
            if not isinstance(position, int) or isinstance(position, bool):
                raise TypeError("position must be an integer")
            if position < 0 or position >= sequence.length:
                raise IndexError("KV position is outside the sequence")
            page_offset, slot = divmod(position, self.page_size)
            item = self._pages[sequence.page_ids[page_offset]][slot]
            if item is None:
                raise RuntimeError("KV page table points to an empty slot")
            return item

    def read_all(self, request_id: str) -> tuple[tuple[Any, Any], ...]:
        with self._lock:
            sequence = self._require_sequence(request_id)
            rows = []
            for position in range(sequence.length):
                page_offset, slot = divmod(position, self.page_size)
                item = self._pages[sequence.page_ids[page_offset]][slot]
                if item is None:
                    raise RuntimeError("KV page table points to an empty slot")
                rows.append(item)
            return tuple(rows)

    def release(self, request_id: str) -> int:
        """Release all pages owned by a request; return the number reclaimed."""
        with self._lock:
            sequence = self._require_sequence(request_id)
            count = len(sequence.page_ids)
            for page_id in sequence.page_ids:
                del self._pages[page_id]
                self._free.append(page_id)
            del self._sequences[request_id]
            return count

    def sequence_length(self, request_id: str) -> int:
        with self._lock:
            return self._require_sequence(request_id).length

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "page_size": self.page_size,
                "total_pages": self.max_pages,
                "used_pages": len(self._pages),
                "free_pages": len(self._free),
                "active_sequences": len(self._sequences),
                "stored_tokens": sum(seq.length for seq in self._sequences.values()),
            }

    def _require_sequence(self, request_id: str) -> _SequencePages:
        try:
            return self._sequences[request_id]
        except KeyError as error:
            raise KeyError(f"unknown sequence: {request_id}") from error
