"""Versioned UTF-8 byte tokenizer with explicit special-token IDs.

This tokenizer is deterministic and dependency-free. It is not a learned
subword tokenizer: each UTF-8 byte maps to one of 256 byte IDs.
"""
from __future__ import annotations

import json
from pathlib import Path


class ByteTokenizer:
    FORMAT = "vanthex-byte-tokenizer-v1"
    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    BYTE_OFFSET = 3
    VOCAB_SIZE = BYTE_OFFSET + 256

    @property
    def vocabulary_size(self) -> int:
        return self.VOCAB_SIZE

    @property
    def pad_id(self) -> int:
        return self.PAD_ID

    @property
    def bos_id(self) -> int:
        return self.BOS_ID

    @property
    def eos_id(self) -> int:
        return self.EOS_ID

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = [self.BYTE_OFFSET + value for value in text.encode("utf-8")]
        return [self.BOS_ID, *ids, self.EOS_ID] if add_special_tokens else ids

    def decode(self, token_ids, *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise ValueError("token IDs must be integers")
            if token_id in (self.PAD_ID, self.BOS_ID, self.EOS_ID):
                if skip_special_tokens:
                    continue
                raise ValueError("special tokens cannot be decoded as UTF-8 bytes")
            if not self.BYTE_OFFSET <= token_id < self.VOCAB_SIZE:
                raise ValueError(f"token ID out of range: {token_id}")
            raw.append(token_id - self.BYTE_OFFSET)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "format": self.FORMAT,
            "vocabulary_size": self.VOCAB_SIZE,
            "special_tokens": {
                "pad": self.PAD_ID, "bos": self.BOS_ID, "eos": self.EOS_ID
            },
            "byte_id_offset": self.BYTE_OFFSET,
            "encoding": "UTF-8 bytes; one token per byte",
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = cls().to_dict()
        if data != expected:
            raise ValueError("unsupported or incompatible tokenizer vocabulary")
        return cls()
