from pathlib import Path

import pytest

from vanthex_algorithm.training import ByteTokenizer


def test_byte_tokenizer_round_trip_unicode():
    tokenizer = ByteTokenizer()
    text = "VANTHEX 空间感知 🚀"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_byte_tokenizer_persists_exact_vocabulary(tmp_path: Path):
    path = tmp_path / "tokenizer.json"
    tokenizer = ByteTokenizer()
    tokenizer.save(path)
    loaded = ByteTokenizer.load(path)
    assert loaded.to_dict() == tokenizer.to_dict()


def test_byte_tokenizer_rejects_incompatible_vocabulary(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text('{"format":"other"}', encoding="utf-8")
    with pytest.raises(ValueError):
        ByteTokenizer.load(path)
