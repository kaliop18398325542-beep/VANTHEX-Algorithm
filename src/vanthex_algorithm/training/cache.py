"""Inference-time per-layer key/value cache for one sequence."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SequenceKVCache:
    """Mutable K/V rows for one SequenceFoundation instance.

    Keys and values are stored as Python float rows, grouped by layer and head.
    The cache is deliberately single-sequence and inference-only.
    """
    model_identity: int | None = None
    token_ids: list[int] = field(default_factory=list)
    keys: list[list[list[tuple[float, ...]]]] = field(default_factory=list)
    values: list[list[list[tuple[float, ...]]]] = field(default_factory=list)

    def bind(self, model) -> None:
        if self.model_identity is not None and self.model_identity != id(model):
            raise ValueError("KV cache belongs to a different model instance")
        if self.model_identity is None:
            self.model_identity = id(model)
            self.keys = []
            self.values = []
            for block in model.blocks:
                heads = block.attention.heads if hasattr(block.attention, "heads") else (block.attention,)
                self.keys.append([[] for _ in heads])
                self.values.append([[] for _ in heads])

    def append(
        self,
        layer_index: int,
        head_index: int,
        key_row: tuple[float, ...],
        value_row: tuple[float, ...],
    ) -> None:
        if self.model_identity is None:
            raise RuntimeError("bind the cache to a model before appending")
        if layer_index < 0 or layer_index >= len(self.keys):
            raise IndexError("cache layer index is out of range")
        if head_index < 0 or head_index >= len(self.keys[layer_index]):
            raise IndexError("cache head index is out of range")
        self.keys[layer_index][head_index].append(tuple(key_row))
        self.values[layer_index][head_index].append(tuple(value_row))

    def reset(self) -> None:
        """Clear all cached tokens and detach the cache from its model."""
        self.model_identity = None
        self.token_ids.clear()
        self.keys.clear()
        self.values.clear()
