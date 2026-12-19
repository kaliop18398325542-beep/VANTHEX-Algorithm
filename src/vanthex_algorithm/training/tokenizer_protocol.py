"""Structural tokenizer contract shared by training and runtime code."""
from __future__ import annotations

from typing import Iterable, Protocol, runtime_checkable


@runtime_checkable
class TokenizerProtocol(Protocol):
    @property
    def vocabulary_size(self) -> int: ...

    @property
    def pad_id(self) -> int: ...

    @property
    def bos_id(self) -> int: ...

    @property
    def eos_id(self) -> int: ...

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...

    def decode(
        self, token_ids: Iterable[int], *, skip_special_tokens: bool = True
    ) -> str: ...
