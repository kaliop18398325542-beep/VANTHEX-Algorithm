"""Incremental PyTorch inference with request-local causal KV caching.

This backend targets the VANTHEX TorchSequenceFoundation architecture. It
uses PyTorch tensor kernels and is separate from the pure-Python CPU runtime.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


def _stable_sampling_scores(row, temperature):
    import torch

    # Subtract before dividing, and avoid a zero/overflowing reciprocal
    # when the caller supplies a subnormal temperature.
    values = row.float() if row.device.type == "mps" else row.double()
    return (values - values.max()) / max(float(temperature), torch.finfo(values.dtype).tiny)


@dataclass
class TorchKVCache:
    """Per-request key/value tensors; never shared between generation calls."""

    model_identity: int
    keys: list[list[Any | None]]
    values: list[list[Any | None]]
    token_ids: list[int] = field(default_factory=list)

    @property
    def sequence_length(self) -> int:
        return len(self.token_ids)

    def reset(self) -> None:
        for layer in self.keys:
            for index in range(len(layer)):
                layer[index] = None
        for layer in self.values:
            for index in range(len(layer)):
                layer[index] = None
        self.token_ids.clear()


def new_torch_kv_cache(model) -> TorchKVCache:
    """Allocate an empty KV cache compatible with one TorchSequenceFoundation."""
    dimensions = getattr(model, "dimensions", None)
    if dimensions is None or not hasattr(model, "parameter"):
        raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
    return TorchKVCache(
        model_identity=id(model),
        keys=[[None for _ in range(dimensions.num_heads)] for _ in range(dimensions.num_layers)],
        values=[[None for _ in range(dimensions.num_heads)] for _ in range(dimensions.num_layers)],
    )


def _linear(model, inputs, prefix: str):
    import torch

    weight = model.parameter(prefix + ".weight")
    bias = model.parameter(prefix + ".bias")
    return torch.matmul(inputs, weight) + bias


def torch_forward_cached(model, token_id: int, cache: TorchKVCache):
    """Consume one token and return its next-token logits using cached K/V.

    The result is numerically equivalent (up to floating-point roundoff) to
    the final-position logits from a full causal forward pass over cache.token_ids.
    This reference implementation supports one sequence per cache.
    """
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("torch_forward_cached requires vanthex-algorithm[torch]") from exc

    dimensions = getattr(model, "dimensions", None)
    if dimensions is None or not hasattr(model, "parameter"):
        raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
    if not isinstance(cache, TorchKVCache) or cache.model_identity != id(model):
        raise ValueError("KV cache belongs to a different model instance")
    if not isinstance(token_id, int) or isinstance(token_id, bool):
        raise ValueError("token_id must be an integer")
    if not 0 <= token_id < dimensions.vocabulary_size:
        raise ValueError("token_id is outside the model vocabulary")
    position = cache.sequence_length
    if position >= dimensions.max_sequence_length:
        raise ValueError("KV cache has reached model context capacity")

    token_table = model.parameter("embedding.token.weight")
    position_table = model.parameter("embedding.position.weight")
    device = token_table.device
    token = torch.tensor([[token_id]], dtype=torch.long, device=device)
    pos = torch.tensor([position], dtype=torch.long, device=device)
    hidden = functional.embedding(token, token_table) + functional.embedding(pos, position_table)
    head_width = dimensions.model_width // dimensions.num_heads

    pending_cache_updates = []
    for layer in range(dimensions.num_layers):
        prefix = f"blocks.{layer}"
        normalized = functional.layer_norm(
            hidden,
            (dimensions.model_width,),
            model.parameter(prefix + ".norm1.gamma"),
            model.parameter(prefix + ".norm1.beta"),
            eps=1e-5,
        )
        head_outputs = []
        pending_keys = []
        pending_values = []

        if dimensions.num_heads == 1:
            head_prefix = prefix + ".attention"
            query = _linear(model, normalized, head_prefix + ".query")
            key = _linear(model, normalized, head_prefix + ".key")
            value = _linear(model, normalized, head_prefix + ".value")
            previous_key = cache.keys[layer][0]
            previous_value = cache.values[layer][0]
            all_keys = key if previous_key is None else torch.cat((previous_key, key), dim=1)
            all_values = value if previous_value is None else torch.cat((previous_value, value), dim=1)
            scores = torch.matmul(query, all_keys.transpose(-2, -1)) * (head_width ** -0.5)
            probabilities = torch.softmax(scores.float(), dim=-1).to(dtype=all_values.dtype)
            attended = torch.matmul(probabilities, all_values)
            head_outputs.append(_linear(model, attended, head_prefix + ".output"))
            pending_keys.append(all_keys)
            pending_values.append(all_values)
            attended_values = head_outputs[0]
        else:
            for head in range(dimensions.num_heads):
                head_prefix = prefix + f".attention.heads.{head}"
                query = _linear(model, normalized, head_prefix + ".query")
                key = _linear(model, normalized, head_prefix + ".key")
                value = _linear(model, normalized, head_prefix + ".value")
                previous_key = cache.keys[layer][head]
                previous_value = cache.values[layer][head]
                all_keys = key if previous_key is None else torch.cat((previous_key, key), dim=1)
                all_values = value if previous_value is None else torch.cat((previous_value, value), dim=1)
                scores = torch.matmul(query, all_keys.transpose(-2, -1)) * (head_width ** -0.5)
                probabilities = torch.softmax(scores.float(), dim=-1).to(dtype=all_values.dtype)
                attended = torch.matmul(probabilities, all_values)
                head_outputs.append(_linear(model, attended, head_prefix + ".output"))
                pending_keys.append(all_keys)
                pending_values.append(all_values)
            joined = torch.cat(head_outputs, dim=-1)
            attended_values = _linear(model, joined, prefix + ".attention.output")

        hidden = hidden + attended_values
        normalized = functional.layer_norm(
            hidden,
            (dimensions.model_width,),
            model.parameter(prefix + ".norm2.gamma"),
            model.parameter(prefix + ".norm2.beta"),
            eps=1e-5,
        )
        fed = torch.relu(_linear(model, normalized, prefix + ".feedforward_in"))
        fed = _linear(model, fed, prefix + ".feedforward_out")
        hidden = hidden + fed

        pending_cache_updates.append((layer, pending_keys, pending_values))

    # Commit only after every transformer layer has completed successfully.
    for layer, pending_keys, pending_values in pending_cache_updates:
        for head in range(dimensions.num_heads):
            cache.keys[layer][head] = pending_keys[head]
            cache.values[layer][head] = pending_values[head]
    cache.token_ids.append(token_id)
    logits = torch.matmul(hidden, model.parameter("output.weight"))
    logits = logits + model.parameter("output.bias")
    return logits[0, 0]



def torch_forward_cached_batch(model, token_ids, caches: list[TorchKVCache]):
    """Consume one token for each request and return a padded-cache decode batch.

    Each request retains an independent cache and may have a different context
    length. K/V rows are padded only for the current attention operation; the
    persistent cache remains unpadded and request-local.
    """
    try:
        import torch
        import torch.nn.functional as functional
        from torch.nn.utils.rnn import pad_sequence
    except ImportError as exc:
        raise RuntimeError("torch_forward_cached_batch requires vanthex-algorithm[torch]") from exc

    dimensions = getattr(model, "dimensions", None)
    if dimensions is None or not hasattr(model, "parameter"):
        raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
    if not isinstance(token_ids, (tuple, list)) or not token_ids:
        raise ValueError("token_ids must be a non-empty sequence")
    if not isinstance(caches, list) or len(caches) != len(token_ids):
        raise ValueError("one KV cache is required for every token")
    if any(not isinstance(token, int) or isinstance(token, bool)
           or not 0 <= token < dimensions.vocabulary_size for token in token_ids):
        raise ValueError("token id is outside the model vocabulary")
    if any(not isinstance(cache, TorchKVCache) or cache.model_identity != id(model)
           for cache in caches):
        raise ValueError("all KV caches must belong to this model instance")
    if len({id(cache) for cache in caches}) != len(caches):
        raise ValueError("each batch row must use a distinct KV cache")
    positions = [cache.sequence_length for cache in caches]
    if any(position >= dimensions.max_sequence_length for position in positions):
        raise ValueError("a KV cache has reached model context capacity")

    token_table = model.parameter("embedding.token.weight")
    position_table = model.parameter("embedding.position.weight")
    device = token_table.device
    token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(1)
    position_tensor = torch.tensor(positions, dtype=torch.long, device=device)
    hidden = functional.embedding(token_tensor, token_table)
    hidden = hidden + functional.embedding(position_tensor, position_table).unsqueeze(1)
    head_width = dimensions.model_width // dimensions.num_heads
    pending_cache_updates = []

    for layer in range(dimensions.num_layers):
        prefix = f"blocks.{layer}"
        normalized = functional.layer_norm(
            hidden,
            (dimensions.model_width,),
            model.parameter(prefix + ".norm1.gamma"),
            model.parameter(prefix + ".norm1.beta"),
            eps=1e-5,
        )
        head_outputs = []
        pending_keys_by_head = []
        pending_values_by_head = []

        for head in range(dimensions.num_heads):
            head_prefix = (
                prefix + ".attention" if dimensions.num_heads == 1
                else prefix + f".attention.heads.{head}"
            )
            query = _linear(model, normalized, head_prefix + ".query").unsqueeze(1)
            key = _linear(model, normalized, head_prefix + ".key")
            value = _linear(model, normalized, head_prefix + ".value")
            all_keys, all_values = [], []
            for row, cache in enumerate(caches):
                old_key = cache.keys[layer][head]
                old_value = cache.values[layer][head]
                row_key = key[row:row + 1]
                row_value = value[row:row + 1]
                all_keys.append(row_key if old_key is None else torch.cat((old_key, row_key), dim=1))
                all_values.append(row_value if old_value is None else torch.cat((old_value, row_value), dim=1))

            lengths = torch.tensor(
                [item.shape[1] for item in all_keys], dtype=torch.long, device=device
            )
            padded_keys = pad_sequence(
                [item.squeeze(0) for item in all_keys], batch_first=True
            ).unsqueeze(1)
            padded_values = pad_sequence(
                [item.squeeze(0) for item in all_values], batch_first=True
            ).unsqueeze(1)
            key_positions = torch.arange(padded_keys.shape[2], device=device)
            key_mask = key_positions[None, None, None, :] < lengths[:, None, None, None]
            attended = functional.scaled_dot_product_attention(
                query,
                padded_keys,
                padded_values,
                attn_mask=key_mask,
                dropout_p=0.0,
                is_causal=False,
            ).squeeze(1)

            if dimensions.num_heads == 1:
                head_outputs.append(_linear(model, attended, head_prefix + ".output"))
            else:
                head_outputs.append(_linear(model, attended, head_prefix + ".output"))
            pending_keys_by_head.append(all_keys)
            pending_values_by_head.append(all_values)

        if dimensions.num_heads == 1:
            attended_values = head_outputs[0]
        else:
            joined = torch.cat(head_outputs, dim=-1)
            attended_values = _linear(model, joined, prefix + ".attention.output")
        hidden = hidden + attended_values
        normalized = functional.layer_norm(
            hidden,
            (dimensions.model_width,),
            model.parameter(prefix + ".norm2.gamma"),
            model.parameter(prefix + ".norm2.beta"),
            eps=1e-5,
        )
        fed = torch.relu(_linear(model, normalized, prefix + ".feedforward_in"))
        fed = _linear(model, fed, prefix + ".feedforward_out")
        hidden = hidden + fed
        pending_cache_updates.append((layer, pending_keys_by_head, pending_values_by_head))

    # Cache writes are committed only after all requests and layers succeed.
    for layer, keys_by_head, values_by_head in pending_cache_updates:
        for head in range(dimensions.num_heads):
            for row, cache in enumerate(caches):
                cache.keys[layer][head] = keys_by_head[head][row]
                cache.values[layer][head] = values_by_head[head][row]
    for cache, token_id in zip(caches, token_ids):
        cache.token_ids.append(token_id)

    logits = torch.matmul(hidden, model.parameter("output.weight"))
    logits = logits + model.parameter("output.bias")
    return logits[:, 0, :]


def generate_torch_batch(
    model,
    prompt_token_ids,
    *,
    max_new_tokens: int = 32,
    eos_token_id: int | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Generate a fixed batch with independent request caches and RNG streams."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("generate_torch_batch requires vanthex-algorithm[torch]") from exc

    dimensions = getattr(model, "dimensions", None)
    if dimensions is None:
        raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
    if not isinstance(prompt_token_ids, (tuple, list)) or not prompt_token_ids:
        raise ValueError("prompt_token_ids must contain at least one prompt")
    prompts = [list(prompt) for prompt in prompt_token_ids]
    for prompt in prompts:
        if not prompt or any(not isinstance(token, int) or isinstance(token, bool)
                             or not 0 <= token < dimensions.vocabulary_size for token in prompt):
            raise ValueError("each prompt must contain valid non-empty token IDs")
        if len(prompt) > dimensions.max_sequence_length:
            raise ValueError("prompt exceeds model context capacity")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if any(len(prompt) + max_new_tokens > dimensions.max_sequence_length for prompt in prompts):
        raise ValueError("prompt plus max_new_tokens exceeds model context capacity")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool)
        or not 1 <= top_k <= dimensions.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and vocabulary_size")
    if eos_token_id is not None and (
        not isinstance(eos_token_id, int) or isinstance(eos_token_id, bool)
        or not 0 <= eos_token_id < dimensions.vocabulary_size
    ):
        raise ValueError("eos_token_id is outside the model vocabulary")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer")

    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError("model must expose parameters")
    device = parameter.device
    generators = []
    for index in range(len(prompts)):
        generator = torch.Generator(device=device)
        if seed is not None:
            generator.manual_seed(seed + index)
        generators.append(generator)

    was_training = model.training
    model.eval()
    caches = [new_torch_kv_cache(model) for _ in prompts]
    generated = [[] for _ in prompts]
    logits = [None for _ in prompts]
    try:
        with torch.inference_mode():
            for index, prompt in enumerate(prompts):
                for token in prompt:
                    logits[index] = torch_forward_cached(model, token, caches[index])

            active = list(range(len(prompts)))
            for _ in range(max_new_tokens):
                next_indices, next_tokens = [], []
                for index in active:
                    row = logits[index].float()
                    if temperature == 0:
                        next_id = int(torch.argmax(row).item())
                    else:
                        scores = _stable_sampling_scores(row, temperature)
                        if top_k is not None:
                            values, indices = torch.topk(scores, top_k)
                            probabilities = torch.softmax(values, dim=-1)
                            selected = int(torch.multinomial(
                                probabilities, 1,
                                generator=generators[index] if seed is not None else None,
                            ).item())
                            next_id = int(indices[selected].item())
                        else:
                            probabilities = torch.softmax(scores, dim=-1)
                            next_id = int(torch.multinomial(
                                probabilities, 1,
                                generator=generators[index] if seed is not None else None,
                            ).item())
                    generated[index].append(next_id)
                    if (eos_token_id is None or next_id != eos_token_id) and len(generated[index]) < max_new_tokens:
                        next_indices.append(index)
                        next_tokens.append(next_id)
                if not next_indices:
                    break
                batch_logits = torch_forward_cached_batch(
                    model, next_tokens, [caches[index] for index in next_indices]
                )
                for row, index in enumerate(next_indices):
                    logits[index] = batch_logits[row]
                active = next_indices
    finally:
        for cache in caches:
            cache.reset()
        model.train(was_training)

    return [
        {
            "token_ids": generated[index],
            "prompt_tokens": len(prompts[index]),
            "generated_tokens": len(generated[index]),
            "weights_status": "caller_supplied_model_unverified",
        }
        for index in range(len(prompts))
    ]

def generate_torch_sequence(
    model,
    prompt_token_ids,
    *,
    max_new_tokens: int = 32,
    eos_token_id: int | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate token IDs with incremental KV caching and bounded context."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("generate_torch_sequence requires vanthex-algorithm[torch]") from exc

    dimensions = getattr(model, "dimensions", None)
    if dimensions is None:
        raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
    if not isinstance(prompt_token_ids, (tuple, list)) or not prompt_token_ids:
        raise ValueError("prompt_token_ids must be a non-empty sequence")
    if any(not isinstance(item, int) or isinstance(item, bool)
           or item < 0 or item >= dimensions.vocabulary_size for item in prompt_token_ids):
        raise ValueError("prompt contains a token outside the model vocabulary")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if len(prompt_token_ids) > dimensions.max_sequence_length:
        raise ValueError("prompt exceeds model context capacity")
    if max_new_tokens > dimensions.max_sequence_length - len(prompt_token_ids):
        raise ValueError("prompt plus max_new_tokens exceeds model context capacity")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool)
        or not 1 <= top_k <= dimensions.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and vocabulary_size")
    if eos_token_id is not None and (
        not isinstance(eos_token_id, int) or isinstance(eos_token_id, bool)
        or not 0 <= eos_token_id < dimensions.vocabulary_size
    ):
        raise ValueError("eos_token_id is outside the model vocabulary")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer")

    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError("model must expose parameters")
    device = parameter.device
    generator = torch.Generator(device=device)
    if seed is not None:
        generator.manual_seed(seed)

    was_training = model.training
    model.eval()
    cache = new_torch_kv_cache(model)
    generated: list[int] = []
    try:
        with torch.inference_mode():
            logits = None
            for token_id in prompt_token_ids:
                logits = torch_forward_cached(model, token_id, cache)
            for _ in range(max_new_tokens):
                if temperature == 0:
                    next_id = int(torch.argmax(logits).item())
                else:
                    scores = _stable_sampling_scores(logits, temperature)
                    if top_k is not None:
                        values, indices = torch.topk(scores, top_k)
                        probabilities = torch.softmax(values, dim=-1)
                        selected = int(torch.multinomial(probabilities, 1, generator=generator).item())
                        next_id = int(indices[selected].item())
                    else:
                        probabilities = torch.softmax(scores, dim=-1)
                        next_id = int(torch.multinomial(probabilities, 1, generator=generator).item())
                generated.append(next_id)
                if eos_token_id is not None and next_id == eos_token_id:
                    break
                if len(generated) < max_new_tokens:
                    logits = torch_forward_cached(model, next_id, cache)
    finally:
        cache.reset()
        model.train(was_training)

    return {
        "token_ids": generated,
        "prompt_tokens": len(prompt_token_ids),
        "generated_tokens": len(generated),
        "weights_status": "caller_supplied_model_unverified",
    }
