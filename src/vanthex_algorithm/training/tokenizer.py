"""Versioned UTF-8 byte tokenizer with explicit special-token IDs.

The model vocabulary may be padded above the 259 IDs used by this tokenizer.
Padded IDs are reserved and must never be sampled or decoded.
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

    def __init__(self, vocabulary_size: int = VOCAB_SIZE):
        if (not isinstance(vocabulary_size, int) or isinstance(vocabulary_size, bool)
                or vocabulary_size < self.VOCAB_SIZE):
            raise ValueError(f"vocabulary_size must be >= {self.VOCAB_SIZE}")
        self._vocabulary_size = vocabulary_size

    @property
    def vocabulary_size(self) -> int:
        return self._vocabulary_size

    @property
    def generation_vocabulary_size(self) -> int:
        """Number of IDs with defined byte-token semantics."""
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
                raise ValueError(f"token ID has no byte-token meaning: {token_id}")
            raw.append(token_id - self.BYTE_OFFSET)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "format": self.FORMAT,
            "vocabulary_size": self.vocabulary_size,
            "special_tokens": {
                "pad": self.PAD_ID, "bos": self.BOS_ID, "eos": self.EOS_ID
            },
            "byte_id_offset": self.BYTE_OFFSET,
            "generation_vocabulary_size": self.VOCAB_SIZE,
            "encoding": "UTF-8 bytes; one token per byte; padded IDs are reserved",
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
        if not isinstance(data, dict) or data.get("format") != cls.FORMAT:
            raise ValueError("unsupported or incompatible tokenizer format")
        vocabulary_size = data.get("vocabulary_size")
        tokenizer = cls(vocabulary_size)
        if data != tokenizer.to_dict():
            raise ValueError("unsupported or incompatible tokenizer vocabulary")
        return tokenizer
