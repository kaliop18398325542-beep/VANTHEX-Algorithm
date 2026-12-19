"""Shared paged KV storage for multiple independent inference requests.

Unlike constructing one PagedSequenceKVCache per request, this manager owns a
single page allocator, so the page budget is global across all active requests.
It is a storage/lifecycle primitive; it does not itself execute batched model
kernels or schedule decode steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .paged_cache import PagedKVCache


@dataclass
class _RequestState:
    model_identity: int
    token_ids: list[int]
    streams: list[list[str]]


class BatchPagedKVCache:
    """One global page pool partitioned into request/layer/head KV streams."""

    def __init__(
        self, *, page_size: int = 16, max_pages: int = 4096,
        max_tokens_per_sequence: int = 8192, max_active_requests: int = 128,
    ) -> None:
        if (not isinstance(max_active_requests, int)
                or isinstance(max_active_requests, bool) or max_active_requests < 1):
            raise ValueError("max_active_requests must be a positive integer")
        self._store = PagedKVCache(
            page_size=page_size, max_pages=max_pages,
            max_tokens_per_sequence=max_tokens_per_sequence,
        )
        self.max_active_requests = max_active_requests
        self._requests: dict[str, _RequestState] = {}

    def bind(self, request_id: str, model: Any) -> None:
        """Allocate independent KV streams for every layer/head of a model."""
        self._validate_request_id(request_id)
        if request_id in self._requests:
            state = self._requests[request_id]
            if state.model_identity != id(model):
                raise ValueError("request cache belongs to a different model instance")
            return
        if len(self._requests) >= self.max_active_requests:
            raise OverflowError("maximum active KV cache requests reached")
        streams: list[list[str]] = []
        allocated: list[str] = []
        try:
            for layer_index, block in enumerate(model.blocks):
                heads = (block.attention.heads
                         if hasattr(block.attention, "heads")
                         else (block.attention,))
                layer_streams = []
                for head_index, _ in enumerate(heads):
                    stream_id = f"{request_id}:{id(self)}:{layer_index}:{head_index}"
                    self._store.allocate_sequence(stream_id)
                    allocated.append(stream_id)
                    layer_streams.append(stream_id)
                streams.append(layer_streams)
        except Exception:
            for stream_id in allocated:
                self._store.release(stream_id)
            raise
        self._requests[request_id] = _RequestState(id(model), [], streams)

    def append(
        self, request_id: str, layer_index: int, head_index: int,
        key_row: tuple[float, ...], value_row: tuple[float, ...],
    ) -> int:
        state = self._state(request_id)
        try:
            stream_id = state.streams[layer_index][head_index]
        except IndexError as error:
            raise IndexError("KV cache layer or head index is out of range") from error
        return self._store.append(stream_id, tuple(key_row), tuple(value_row))

    def read(self, request_id: str, layer_index: int, head_index: int):
        state = self._state(request_id)
        try:
            stream_id = state.streams[layer_index][head_index]
        except IndexError as error:
            raise IndexError("KV cache layer or head index is out of range") from error
        return self._store.read_all(stream_id)

    def append_token(self, request_id: str, token_id: int) -> None:
        if not isinstance(token_id, int) or isinstance(token_id, bool) or token_id < 0:
            raise ValueError("token_id must be a non-negative integer")
        self._state(request_id).token_ids.append(token_id)

    def token_ids(self, request_id: str) -> tuple[int, ...]:
        return tuple(self._state(request_id).token_ids)

    def token_ids_view(self, request_id: str) -> list[int]:
        """Return the request-owned token history for a zero-copy cache adapter."""
        return self._state(request_id).token_ids

    def model_identity(self, request_id: str) -> int:
        """Return the identity of the model bound to a request."""
        return self._state(request_id).model_identity

    def layer_head_counts(self, request_id: str) -> tuple[int, ...]:
        """Return the number of KV streams allocated for each model layer."""
        return tuple(len(layer) for layer in self._state(request_id).streams)

    def sequence_length(self, request_id: str, layer_index: int, head_index: int) -> int:
        state = self._state(request_id)
        try:
            stream_id = state.streams[layer_index][head_index]
        except IndexError as error:
            raise IndexError("KV cache layer or head index is out of range") from error
        return self._store.sequence_length(stream_id)

    def release(self, request_id: str) -> int:
        """Release every page owned by a request and remove its token history."""
        state = self._state(request_id)
        released = 0
        for layer in state.streams:
            for stream_id in layer:
                released += self._store.release(stream_id)
        del self._requests[request_id]
        return released

    def snapshot(self) -> dict[str, int]:
        result = self._store.snapshot()
        result["active_requests"] = len(self._requests)
        result["max_active_requests"] = self.max_active_requests
        return result

    def _state(self, request_id: str) -> _RequestState:
        self._validate_request_id(request_id)
        try:
            return self._requests[request_id]
        except KeyError as error:
            raise KeyError(f"unknown KV cache request: {request_id}") from error

    @staticmethod
    def _validate_request_id(request_id: str) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
