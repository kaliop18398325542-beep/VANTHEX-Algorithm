import json

import pytest

tokenizers = pytest.importorskip("tokenizers")

from vanthex_algorithm.training.student_tokenizer import (
    StudentBPETokenizer, train_student_tokenizer,
)


def test_student_tokenizer_round_trip_and_vocab_alignment(tmp_path):
    corpus = tmp_path / "teacher.jsonl"
    lines = []
    for index in range(100):
        lines.append(json.dumps({
            "prompt": f"请解释缓存系统和算法设计 {index}",
            "response": f"缓存系统可以减少重复计算。算法设计需要考虑边界条件 {index}",
        }, ensure_ascii=False))
    corpus.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    output = tmp_path / "student-tokenizer"
    manifest = train_student_tokenizer([corpus], output, vocabulary_size=300, min_frequency=1)
    tokenizer = StudentBPETokenizer.load(output)
    encoded = tokenizer.encode("你好 VANTHEX")
    assert tokenizer.vocabulary_size == 300
    assert encoded[0] == tokenizer.bos_id
    assert encoded[-1] == tokenizer.eos_id
    assert tokenizer.decode(encoded) == "你好 VANTHEX"
    assert manifest["vocabulary_size"] == 300


def test_student_tokenizer_rejects_corrupt_manifest(tmp_path):
    corpus = tmp_path / "teacher.jsonl"
    corpus.write_text(json.dumps({"prompt": "abc", "response": "def"}) + "\\n", encoding="utf-8")
    output = tmp_path / "student-tokenizer"
    train_student_tokenizer([corpus], output, vocabulary_size=270, min_frequency=1)
    path = output / "tokenizer_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["tokenizer_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        StudentBPETokenizer.load(output)
