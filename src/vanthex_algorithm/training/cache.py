"""Inference-time K/V cache implementations for one sequence."""
from __future__ import annotations

from dataclasses import dataclass, field

from .paged_cache import PagedKVCache


@dataclass
class SequenceKVCache:
    """Contiguous per-layer K/V rows for one sequence (reference backend)."""
    model_identity: int | None = None
    token_ids: list[int] = field(default_factory=list)
    keys: list[list[list[tuple[float, ...]]]] = field(default_factory=list)
    values: list[list[list[tuple[float, ...]]]] = field(default_factory=list)

    def bind(self, model) -> None:
        if self.model_identity is not None and self.model_identity != id(model):
            raise ValueError("KV cache belongs to a different model instance")
        if self.model_identity is None:
            self.model_identity = id(model)
            self.keys, self.values = [], []
            for block in model.blocks:
                heads = block.attention.heads if hasattr(block.attention, "heads") else (block.attention,)
                self.keys.append([[] for _ in heads])
                self.values.append([[] for _ in heads])

    def append(self, layer_index: int, head_index: int,
               key_row: tuple[float, ...], value_row: tuple[float, ...]) -> None:
        if self.model_identity is None:
            raise RuntimeError("bind the cache to a model before appending")
        if layer_index < 0 or layer_index >= len(self.keys):
            raise IndexError("cache layer index is out of range")
        if head_index < 0 or head_index >= len(self.keys[layer_index]):
            raise IndexError("cache head index is out of range")
        self.keys[layer_index][head_index].append(tuple(key_row))
        self.values[layer_index][head_index].append(tuple(value_row))

    def reset(self) -> None:
        self.model_identity = None
        self.token_ids.clear()
        self.keys.clear()
        self.values.clear()


class PagedSequenceKVCache:
    """SequenceKVCache-compatible adapter backed by fixed-size KV pages.

    Each layer/head stream has an independent page table. This keeps token
    positions aligned with the existing attention implementation while using
    the shared bounded page allocator. It is an integration/reference backend,
    not a packed tensor or GPU-optimized cache.
    """
    def __init__(self, *, page_size: int = 16, max_pages: int = 4096,
                 max_tokens_per_sequence: int = 8192) -> None:
        self._store = PagedKVCache(page_size=page_size, max_pages=max_pages,
                                   max_tokens_per_sequence=max_tokens_per_sequence)
        self.model_identity: int | None = None
        self.token_ids: list[int] = []
        self._streams: list[list[str]] = []

    def bind(self, model) -> None:
        if self.model_identity is not None and self.model_identity != id(model):
            raise ValueError("KV cache belongs to a different model instance")
        if self.model_identity is None:
            streams = []
            for layer_index, block in enumerate(model.blocks):
                heads = block.attention.heads if hasattr(block.attention, "heads") else (block.attention,)
                layer_streams = []
                for head_index, _ in enumerate(heads):
                    stream_id = f"{id(self)}:{layer_index}:{head_index}"
                    self._store.allocate_sequence(stream_id)
                    layer_streams.append(stream_id)
                streams.append(layer_streams)
            self._streams = streams
            self.model_identity = id(model)

    @property
    def keys(self):
        return [[ [row[0] for row in self._store.read_all(stream)]
                  for stream in layer ] for layer in self._streams]

    @property
    def values(self):
        return [[ [row[1] for row in self._store.read_all(stream)]
                  for stream in layer ] for layer in self._streams]

    def append(self, layer_index: int, head_index: int,
               key_row: tuple[float, ...], value_row: tuple[float, ...]) -> None:
        if self.model_identity is None:
            raise RuntimeError("bind the cache to a model before appending")
        try:
            stream = self._streams[layer_index][head_index]
        except IndexError as error:
            raise IndexError("cache layer or head index is out of range") from error
        self._store.append(stream, tuple(key_row), tuple(value_row))

    def reset(self) -> None:
        for layer in self._streams:
            for stream in layer:
                self._store.release(stream)
        self._streams.clear()
        self.token_ids.clear()
        self.model_identity = None

    def snapshot(self) -> dict[str, int]:
        return self._store.snapshot()
