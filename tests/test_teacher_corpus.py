import hashlib
import json

import pytest

from vanthex_algorithm.training.teacher_corpus import (
    PROMPT_CATEGORIES, _record, generate_teacher_corpus, verify_teacher_corpus,
)


REVISION = "a" * 40


def test_record_round_trip_and_provenance(tmp_path):
    path = tmp_path / "teacher.jsonl"
    item = _record(
        "解释缓存", "缓存用于减少重复计算。", category="zh_chat",
        model="Qwen/Qwen2.5-0.5B-Instruct", revision=REVISION,
        tokenizer="Qwen/Qwen2.5-0.5B-Instruct",
        generation={"seed": 7, "temperature": 0.7},
    )
    path.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    result = verify_teacher_corpus(path)
    assert result["samples"] == 1
    assert result["teacher_revision"] == REVISION
    assert result["counts_by_category"] == {"zh_chat": 1}


def test_verifier_rejects_tampered_sample(tmp_path):
    path = tmp_path / "bad.jsonl"
    item = _record(
        "prompt", "response", category="en_chat", model="teacher",
        revision=REVISION, tokenizer="teacher-tokenizer", generation={"seed": 1},
    )
    item["response"] = "tampered"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        verify_teacher_corpus(path)


def test_verifier_rejects_mixed_revision(tmp_path):
    path = tmp_path / "mixed.jsonl"
    items = [
        _record("p1", "r1", category="zh_chat", model="teacher", revision=REVISION,
                tokenizer="tok", generation={}),
        _record("p2", "r2", category="zh_chat", model="teacher", revision="b" * 40,
                tokenizer="tok", generation={}),
    ]
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    with pytest.raises(ValueError, match="mixes teacher revisions"):
        verify_teacher_corpus(path)


@pytest.mark.parametrize("revision", ["main", "abc", "", None])
def test_generation_requires_immutable_revision(tmp_path, revision):
    with pytest.raises(ValueError, match="40-character"):
        generate_teacher_corpus(tmp_path / "out.jsonl", revision=revision)


def test_prompt_categories_are_defined():
    assert {"zh_chat", "en_chat", "math", "code", "reasoning", "structured"} <= set(PROMPT_CATEGORIES)
