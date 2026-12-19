"""Train and load a VANTHEX-owned BPE tokenizer for the 32K student vocabulary.

The tokenizer is trained from text, not copied from the teacher. This keeps
teacher token IDs out of the student model and makes the vocabulary dimension
explicitly verifiable against the model profile.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

from .tokenizer_protocol import TokenizerProtocol

SPECIAL_TOKENS = ("[PAD]", "[BOS]", "[EOS]", "[UNK]")


class StudentBPETokenizer(TokenizerProtocol):
    """Student BPE tokenizer implementing the shared TokenizerProtocol."""
    FORMAT = "vanthex-student-bpe-v1"

    def __init__(self, tokenizer, *, metadata: dict):
        self._tokenizer = tokenizer
        self.metadata = dict(metadata)
        self._pad_id = tokenizer.token_to_id("[PAD]")
        self._bos_id = tokenizer.token_to_id("[BOS]")
        self._eos_id = tokenizer.token_to_id("[EOS]")
        self._unk_id = tokenizer.token_to_id("[UNK]")
        if None in (self._pad_id, self._bos_id, self._eos_id, self._unk_id):
            raise ValueError("student tokenizer is missing required special tokens")
        if tokenizer.get_vocab_size(with_added_tokens=True) != metadata["vocabulary_size"]:
            raise ValueError("tokenizer vocabulary does not match its metadata")

    @property
    def pad_id(self) -> int:
        return self._pad_id

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def unk_id(self) -> int:
        return self._unk_id

    @property
    def vocabulary_size(self) -> int:
        return self._tokenizer.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        return [self.bos_id, *ids, self.eos_id] if add_special_tokens else ids

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        values = list(token_ids)
        if any(not isinstance(value, int) or isinstance(value, bool) or
               not 0 <= value < self.vocabulary_size for value in values):
            raise ValueError("token ID is outside the student vocabulary")
        if skip_special_tokens:
            values = [value for value in values if value not in
                      (self.pad_id, self.bos_id, self.eos_id)]
        return self._tokenizer.decode(values, skip_special_tokens=False)

    def save(self, directory: str | Path) -> dict:
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        tokenizer_path = destination / "tokenizer.json"
        temporary = tokenizer_path.with_name(tokenizer_path.name + ".tmp")
        self._tokenizer.save(str(temporary))
        os.replace(temporary, tokenizer_path)
        tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        manifest = {
            **self.metadata,
            "format": self.FORMAT,
            "tokenizer_file": tokenizer_path.name,
            "tokenizer_sha256": tokenizer_sha256,
            "special_tokens": {
                "pad": self.pad_id, "bos": self.bos_id,
                "eos": self.eos_id, "unk": self.unk_id,
            },
        }
        manifest_path = destination / "tokenizer_manifest.json"
        temp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
        temp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp_manifest, manifest_path)
        return manifest

    @classmethod
    def load(cls, directory: str | Path) -> "StudentBPETokenizer":
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("student BPE tokenizer requires the teacher extra: pip install 'vanthex-algorithm[teacher]'") from exc
        root = Path(directory)
        manifest = json.loads((root / "tokenizer_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != cls.FORMAT or manifest.get("tokenizer_file") != "tokenizer.json":
            raise ValueError("unsupported student tokenizer manifest")
        tokenizer_path = root / "tokenizer.json"
        digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if digest != manifest.get("tokenizer_sha256"):
            raise ValueError("student tokenizer checksum mismatch")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        return cls(tokenizer, metadata=manifest)


def _iter_training_texts(corpus_paths: Iterable[str | Path]):
    for path in corpus_paths:
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON in {path} line {line_number}") from exc
                if not isinstance(item, dict) or not isinstance(item.get("prompt"), str) or not isinstance(item.get("response"), str):
                    raise ValueError(f"invalid teacher sample in {path} line {line_number}")
                yield item["prompt"]
                yield item["response"]


def train_student_tokenizer(
    corpus_paths: Iterable[str | Path], output_directory: str | Path, *,
    vocabulary_size: int = 32768, min_frequency: int = 2,
) -> dict:
    """Train a byte-complete BPE vocabulary and bind it to the student profile."""
    if not isinstance(vocabulary_size, int) or isinstance(vocabulary_size, bool) or vocabulary_size < 260:
        raise ValueError("vocabulary_size must be an integer >= 260")
    if not isinstance(min_frequency, int) or isinstance(min_frequency, bool) or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")
    paths = tuple(Path(path) for path in corpus_paths)
    if not paths:
        raise ValueError("at least one teacher corpus path is required")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError("student BPE tokenizer requires the teacher extra: pip install 'vanthex-algorithm[teacher]'") from exc

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocabulary_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(_iter_training_texts(paths), trainer=trainer)
    actual = tokenizer.get_vocab_size(with_added_tokens=True)
    if actual != vocabulary_size:
        raise ValueError(
            f"corpus produced vocabulary size {actual}, but student profile requires "
            f"{vocabulary_size}; provide a larger and more diverse corpus"
        )
    wrapper = StudentBPETokenizer(tokenizer, metadata={
        "vocabulary_size": vocabulary_size,
        "min_frequency": min_frequency,
        "training_corpora": [str(path) for path in paths],
        "tokenizer_algorithm": "BPE with ByteLevel pre-tokenization",
    })
    return wrapper.save(output_directory)


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Train the VANTHEX student BPE tokenizer.")
    parser.add_argument("--corpus", action="append", required=True, help="teacher JSONL; repeat for multiple files")
    parser.add_argument("--output", required=True)
    parser.add_argument("--vocabulary-size", type=int, default=32768)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args(argv)
    print(json.dumps(train_student_tokenizer(
        args.corpus, args.output, vocabulary_size=args.vocabulary_size,
        min_frequency=args.min_frequency,
    ), ensure_ascii=False, indent=2))
    return 0
