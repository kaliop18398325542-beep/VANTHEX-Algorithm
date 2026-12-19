"""Bounded FIFO continuous-batching admission and decode-step scheduler.

This module schedules request metadata only. The caller executes the returned
DecodeBatch with a model kernel, then reports each request's next token via
advance() or completes/cancels it. It does not perform model inference.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .batch import DecodeBatch


@dataclass
class _ScheduledRequest:
    request_id: str
    next_token_id: int
    position_id: int


class ContinuousBatchScheduler:
    """FIFO admission with a bounded active decode set and waiting queue."""

    def __init__(self, *, max_batch_size: int = 8, max_waiting: int = 256) -> None:
        for name, value in (("max_batch_size", max_batch_size),
                            ("max_waiting", max_waiting)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.max_batch_size = max_batch_size
        self.max_waiting = max_waiting
        self._waiting: OrderedDict[str, _ScheduledRequest] = OrderedDict()
        self._active: OrderedDict[str, _ScheduledRequest] = OrderedDict()

    def submit(self, request_id: str, next_token_id: int, position_id: int) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        if request_id in self._waiting or request_id in self._active:
            raise ValueError("request_id is already scheduled")
        if (not isinstance(next_token_id, int) or isinstance(next_token_id, bool)
                or next_token_id < 0):
            raise ValueError("next_token_id must be a non-negative integer")
        if (not isinstance(position_id, int) or isinstance(position_id, bool)
                or position_id < 0):
            raise ValueError("position_id must be a non-negative integer")
        request = _ScheduledRequest(request_id, next_token_id, position_id)
        # Reserve a free decode slot immediately when no older waiter exists.
        # This makes max_waiting describe queued requests, not requests that
        # could already enter the active set.
        if len(self._active) < self.max_batch_size and not self._waiting:
            self._active[request_id] = request
            return
        if len(self._waiting) >= self.max_waiting:
            raise OverflowError("continuous-batching waiting queue is full")
        self._waiting[request_id] = request

    def next_batch(self) -> DecodeBatch | None:
        """Admit FIFO waiters into free slots and return the active decode step."""
        while self._waiting and len(self._active) < self.max_batch_size:
            request_id, request = self._waiting.popitem(last=False)
            self._active[request_id] = request
        if not self._active:
            return None
        requests = tuple(
            (item.request_id, item.next_token_id, item.position_id)
            for item in self._active.values()
        )
        return DecodeBatch.from_active(requests)

    def advance(self, request_id: str, next_token_id: int) -> None:
        """Record the model's sampled token and move this request one position."""
        request = self._active.get(request_id)
        if request is None:
            raise KeyError(f"request is not active: {request_id}")
        if (not isinstance(next_token_id, int) or isinstance(next_token_id, bool)
                or next_token_id < 0):
            raise ValueError("next_token_id must be a non-negative integer")
        request.next_token_id = next_token_id
        request.position_id += 1

    def finish(self, request_id: str) -> None:
        """Remove a completed request from the active set or waiting queue."""
        if request_id in self._active:
            del self._active[request_id]
            return
        if request_id in self._waiting:
            del self._waiting[request_id]
            return
        raise KeyError(f"unknown scheduled request: {request_id}")

    def cancel(self, request_id: str) -> bool:
        """Cancel a request; return False when it is not currently scheduled."""
        if request_id in self._active:
            del self._active[request_id]
            return True
        if request_id in self._waiting:
            del self._waiting[request_id]
            return True
        return False

    def snapshot(self) -> dict[str, int]:
        return {
            "active": len(self._active),
            "waiting": len(self._waiting),
            "max_batch_size": self.max_batch_size,
            "max_waiting": self.max_waiting,
        }
