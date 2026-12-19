"""Autoregressive decoding for causal SequenceFoundation models."""
from __future__ import annotations

import math
import random
from typing import Sequence

from .sequence import SequenceFoundation
from .cache import SequenceKVCache


def autoregressive_generate(
    model: SequenceFoundation,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_token_id: int | None = None,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[int]:
    """Generate token IDs with optional per-layer key/value caching.

    temperature=0 selects greedy decoding. Positive temperature samples from
    the temperature-scaled distribution. Optional top_k restricts candidates.
    Sliding-window overflow resets and replays the retained context so learned
    absolute positions remain identical to uncached decoding.
    """
    if not model.causal:
        raise ValueError("autoregressive generation requires model.causal=True")
    tokens = list(prompt_ids)
    if not tokens:
        raise ValueError("prompt_ids must not be empty")
    if any(not isinstance(value, int) or isinstance(value, bool)
           or value < 0 or value >= model.vocabulary_size for value in tokens):
        raise ValueError("prompt token IDs must be valid vocabulary indices")
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool)
        or top_k < 1 or top_k > model.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and vocabulary_size")
    if eos_token_id is not None and not 0 <= eos_token_id < model.vocabulary_size:
        raise ValueError("eos_token_id must be a valid vocabulary index")

    max_context = model.embedding.position_table.weight.shape[0]
    if len(tokens) > max_context:
        raise ValueError("prompt exceeds learned position-embedding capacity")
    if not isinstance(use_cache, bool):
        raise ValueError("use_cache must be a boolean")
    rng = random.Random(seed)
    cache = SequenceKVCache() if use_cache else None
    if use_cache:
        logits = None
        for token in tokens:
            logits = model.forward_cached(token, cache)
    else:
        logits = model(tokens)

    for _ in range(max_new_tokens):
        row = logits.data[-model.vocabulary_size:]
        if temperature == 0.0:
            next_id = max(range(len(row)), key=lambda index: row[index])
        else:
            scaled = [value / temperature for value in row]
            candidates = sorted(
                range(len(scaled)), key=lambda index: scaled[index], reverse=True
            )
            if top_k is not None:
                candidates = candidates[:top_k]
            peak = max(scaled[index] for index in candidates)
            weights = [math.exp(scaled[index] - peak) for index in candidates]
            next_id = rng.choices(candidates, weights=weights, k=1)[0]
        tokens.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break
        if len(tokens) > max_context:
            tokens = tokens[-max_context:]

        if use_cache:
            cached_prefix = cache.token_ids
            if tokens[:len(cached_prefix)] == cached_prefix:
                for token in tokens[len(cached_prefix):]:
                    logits = model.forward_cached(token, cache)
            else:
                cache = SequenceKVCache()
                for token in tokens:
                    logits = model.forward_cached(token, cache)
        else:
            logits = model(tokens)
    return tokens
