"""Provenance-preserving text corpus generation from a pinned teacher model.

Teacher token IDs are decoded to text and are never reused as student token IDs.
The resulting JSONL is suitable for a later student-tokenizer encoding stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Iterable

TEACHER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT_CATEGORIES = {
    "zh_chat": [
        "请用清晰、准确的中文解释：{topic}。给出一个简短例子。",
        "围绕“{topic}”进行一段自然、实用的中文问答，避免编造事实。",
    ],
    "en_chat": [
        "Explain {topic} clearly in English and give one concise example.",
        "Write a helpful, accurate English response about {topic}.",
    ],
    "math": [
        "Solve this arithmetic or algebra question step by step, then verify the result: {topic}",
        "Explain the mathematical idea behind {topic}, including a worked example.",
    ],
    "code": [
        "Provide a concise Python implementation for {topic}. Explain edge cases and complexity.",
        "Review this programming task and propose a correct, testable solution: {topic}",
    ],
    "reasoning": [
        "Analyze the following problem. State assumptions, reason carefully, and give a supported conclusion: {topic}",
        "Compare possible approaches to {topic}; explain trade-offs and identify uncertainty.",
    ],
    "structured": [
        "Return a valid JSON object with keys \"summary\", \"steps\", and \"caveats\" about: {topic}",
        "Represent the following information as valid JSON only. Do not add markdown fences: {topic}",
    ],
}

DEFAULT_TOPICS = [
    "如何设计可复现的软件测试",
    "解释缓存一致性与失效策略",
    "如何安全地处理用户输入",
    "线性代数中的矩阵乘法",
    "Python 中的迭代器与生成器",
    "如何分析一个算法的时间复杂度",
    "训练数据质量与数据泄漏",
    "可靠系统中的错误处理",
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def _record(prompt: str, response: str, *, category: str, model: str,
            revision: str, tokenizer: str, generation: dict) -> dict:
    payload = {
        "format": "vanthex-teacher-sample-v1",
        "category": category,
        "prompt": prompt,
        "response": response,
        "teacher_model": model,
        "teacher_revision": revision,
        "teacher_tokenizer": tokenizer,
        "generation": generation,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["sample_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def generate_teacher_corpus(
    output: str | Path, *, revision: str, samples_per_category: int = 100,
    max_new_tokens: int = 384, seed: int = 20261219,
    model_name: str = TEACHER_MODEL, topics: Iterable[str] = DEFAULT_TOPICS,
    categories: Iterable[str] | None = None, device_map: str = "auto",
) -> dict:
    """Generate a deduplicated JSONL corpus using a pinned Hugging Face revision."""
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("revision must be an immutable 40-character Hugging Face commit SHA")
    if not isinstance(samples_per_category, int) or isinstance(samples_per_category, bool) or samples_per_category < 1:
        raise ValueError("samples_per_category must be a positive integer")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 4096:
        raise ValueError("max_new_tokens must be between 1 and 4096")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    topic_list = tuple(topics)
    if not topic_list or any(not isinstance(item, str) or not item.strip() for item in topic_list):
        raise ValueError("topics must contain non-empty strings")
    selected = tuple(categories) if categories is not None else tuple(PROMPT_CATEGORIES)
    if not selected or any(category not in PROMPT_CATEGORIES for category in selected):
        raise ValueError("categories contain an unknown category")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("teacher generation requires: pip install 'vanthex-algorithm[teacher]'") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, torch_dtype="auto",
        device_map=device_map, trust_remote_code=False,
    )
    model.eval()
    torch.manual_seed(seed)
    generation = {
        "do_sample": True, "temperature": 0.7, "top_p": 0.9,
        "max_new_tokens": max_new_tokens, "seed": seed,
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    counts = {category: 0 for category in selected}
    fd, temporary_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream, torch.inference_mode():
            for category in selected:
                templates = PROMPT_CATEGORIES[category]
                attempt = 0
                limit = samples_per_category * 4
                while counts[category] < samples_per_category and attempt < limit:
                    topic = topic_list[(attempt + counts[category]) % len(topic_list)]
                    template = templates[attempt % len(templates)]
                    prompt = template.format(topic=topic)
                    messages = [{"role": "user", "content": prompt}]
                    rendered = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    encoded = tokenizer(rendered, return_tensors="pt")
                    device = model.get_input_embeddings().weight.device
                    encoded = {key: value.to(device) for key, value in encoded.items()}
                    # Transformers generate() does not expose a stable public
                    # generator argument across supported versions. Seed the
                    # active device immediately before each single-sample call.
                    sample_seed = seed + attempt + counts[category] * 1009
                    torch.manual_seed(sample_seed)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(sample_seed)
                    output_ids = model.generate(
                        **encoded, do_sample=True, temperature=0.7, top_p=0.9,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    generated = output_ids[0, encoded["input_ids"].shape[1]:]
                    response = tokenizer.decode(generated, skip_special_tokens=True).strip()
                    attempt += 1
                    if not response or _normalize(response) in seen:
                        continue
                    seen.add(_normalize(response))
                    sample_generation = {**generation, "sample_seed": sample_seed}
                    item = _record(
                        prompt, response, category=category, model=model_name,
                        revision=revision, tokenizer=getattr(tokenizer, "name_or_path", model_name),
                        generation=sample_generation,
                    )
                    stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                    counts[category] += 1
                if counts[category] != samples_per_category:
                    raise RuntimeError(
                        f"could only generate {counts[category]} unique samples for "
                        f"{category}; requested {samples_per_category}"
                    )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return {
        "path": str(destination), "samples": sum(counts.values()),
        "counts_by_category": counts, "sha256": digest,
        "teacher_model": model_name, "teacher_revision": revision,
        "teacher_tokenizer": getattr(tokenizer, "name_or_path", model_name),
    }


def verify_teacher_corpus(path: str | Path) -> dict:
    """Validate JSONL schema, per-record hashes, pinned provenance and uniqueness."""
    seen, categories, revision, model = set(), {}, None, None
    count = 0
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            required = {"format", "category", "prompt", "response", "teacher_model",
                        "teacher_revision", "teacher_tokenizer", "generation", "sample_sha256"}
            if not isinstance(item, dict) or set(item) != required:
                raise ValueError(f"invalid sample fields on line {line_number}")
            if item["format"] != "vanthex-teacher-sample-v1":
                raise ValueError(f"unsupported sample format on line {line_number}")
            if not all(isinstance(item[key], str) and item[key].strip()
                       for key in ("category", "prompt", "response", "teacher_model",
                                   "teacher_revision", "teacher_tokenizer")):
                raise ValueError(f"empty or invalid text field on line {line_number}")
            if not re.fullmatch(r"[0-9a-fA-F]{40}", item["teacher_revision"]):
                raise ValueError(f"teacher revision is not pinned on line {line_number}")
            checksum = item.pop("sample_sha256")
            canonical = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if checksum != expected:
                raise ValueError(f"sample checksum mismatch on line {line_number}")
            key = _normalize(item["response"])
            if key in seen:
                raise ValueError(f"duplicate response on line {line_number}")
            seen.add(key)
            if revision is not None and revision != item["teacher_revision"]:
                raise ValueError("corpus mixes teacher revisions")
            if model is not None and model != item["teacher_model"]:
                raise ValueError("corpus mixes teacher models")
            revision, model = item["teacher_revision"], item["teacher_model"]
            categories[item["category"]] = categories.get(item["category"], 0) + 1
            count += 1
    return {"samples": count, "counts_by_category": categories,
            "teacher_model": model, "teacher_revision": revision}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a pinned-teacher VANTHEX distillation corpus.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="immutable 40-character Hugging Face commit SHA")
    parser.add_argument("--samples-per-category", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--categories", nargs="*", choices=tuple(PROMPT_CATEGORIES))
    args = parser.parse_args(argv)
    result = generate_teacher_corpus(
        args.output, revision=args.revision,
        samples_per_category=args.samples_per_category,
        max_new_tokens=args.max_new_tokens, seed=args.seed,
        device_map=args.device_map, categories=args.categories,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
