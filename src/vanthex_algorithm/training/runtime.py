"""Bounded, lifecycle-managed inference runtime for VANTHEX causal models.

This is a CPU reference serving runtime. It provides deterministic startup,
warmup, bounded concurrent requests, health metrics and graceful shutdown.
It is not a distributed GPU inference engine.
"""
from __future__ import annotations

import asyncio
import codecs
import math
import random
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .cache import BatchPagedSequenceKVCacheView, SequenceKVCache
from .batch_cache import BatchPagedKVCache
from .batch import DecodeBatch
from .scheduler import ContinuousBatchScheduler
from .checkpoint import load_weights
from .factory import create_sequence_foundation
from .generation import autoregressive_generate
from .sequence import SequenceFoundation, sequence_parameter_registry
from .tokenizer import ByteTokenizer


class RuntimeState(str, Enum):
    CREATED = "created"
    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True)
class RuntimeConfig:
    """Resource and model settings for one runtime process."""

    model_width: int = 32
    max_sequence_length: int = 32
    num_layers: int = 2
    feedforward_width: int = 64
    num_heads: int = 1
    seed: int = 17
    max_concurrent_requests: int = 1
    max_pending_requests: int = 8
    request_timeout_seconds: float = 30.0
    max_new_tokens: int = 32
    use_kv_cache: bool = True
    allow_untrained: bool = False

    def __post_init__(self) -> None:
        integer_fields = (
            "model_width", "max_sequence_length", "num_layers",
            "feedforward_width", "num_heads", "max_concurrent_requests",
            "max_pending_requests", "max_new_tokens",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.model_width < 2 or self.model_width % self.num_heads:
            raise ValueError("model_width must be >= 2 and divisible by num_heads")
        if not math.isfinite(self.request_timeout_seconds) or self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be finite and positive")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if not isinstance(self.use_kv_cache, bool) or not isinstance(self.allow_untrained, bool):
            raise ValueError("use_kv_cache and allow_untrained must be booleans")


@dataclass(frozen=True)
class RuntimeSnapshot:
    state: str
    model_type: str
    weights_status: str
    model_width: int
    max_sequence_length: int
    num_layers: int
    max_concurrent_requests: int
    max_pending_requests: int
    requests_total: int
    requests_failed: int
    tokens_generated: int
    active_requests: int
    average_latency_ms: float


class RuntimeOverloadedError(RuntimeError):
    """Raised when the bounded request queue is full or a request times out."""


class VANTHEXRuntime:
    """Thread-safe inference facade around one read-only causal model.

    Model parameters are never updated by inference. Each request owns its own
    KV cache, so concurrent requests cannot leak tokens or cache state.
    """

    def __init__(
        self,
        model: SequenceFoundation | None = None,
        *,
        tokenizer: ByteTokenizer | None = None,
        config: RuntimeConfig | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.tokenizer = tokenizer or ByteTokenizer()
        self.model = model
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self._state = RuntimeState.CREATED
        self._condition = threading.Condition()
        self._queue_slots = threading.BoundedSemaphore(
            self.config.max_concurrent_requests + self.config.max_pending_requests
        )
        self._execution_slots = threading.BoundedSemaphore(
            self.config.max_concurrent_requests
        )
        self._inflight = 0
        self._active = 0
        self._requests_total = 0
        self._requests_failed = 0
        self._tokens_generated = 0
        self._latency_total = 0.0
        self._weights_status = "not_loaded"
        self._model_type = "vanthex-causal-sequence"

    @property
    def state(self) -> RuntimeState:
        with self._condition:
            return self._state

    def start(self) -> RuntimeSnapshot:
        """Load weights if configured, run a warmup forward pass, then become ready."""
        with self._condition:
            if self._state is not RuntimeState.CREATED:
                raise RuntimeError(f"runtime cannot start from state {self._state.value}")
            self._state = RuntimeState.STARTING
        try:
            if self.model is None:
                self.model = create_sequence_foundation(
                    vocabulary_size=self.tokenizer.VOCAB_SIZE,
                    model_width=self.config.model_width,
                    max_sequence_length=self.config.max_sequence_length,
                    num_layers=self.config.num_layers,
                    feedforward_width=self.config.feedforward_width,
                    seed=self.config.seed,
                    causal=True,
                    num_heads=self.config.num_heads,
                )
                self._weights_status = "random_initialization_not_trained"
                if self.weights_path is not None:
                    metadata = load_weights(
                        self.weights_path, sequence_parameter_registry(self.model), strict=True
                    )
                    self._weights_status = str(
                        metadata.get("weights_status", "loaded_weights_status_unverified")
                    )
                    self._model_type = str(metadata.get("model_type", self._model_type))
                elif not self.config.allow_untrained:
                    raise ValueError(
                        "no trained weights supplied; pass weights_path or explicitly set allow_untrained=True"
                    )
            else:
                if self.weights_path is not None:
                    metadata = load_weights(
                        self.weights_path, sequence_parameter_registry(self.model), strict=True
                    )
                    self._weights_status = str(
                        metadata.get("weights_status", "loaded_weights_status_unverified")
                    )
                    self._model_type = str(metadata.get("model_type", self._model_type))
                else:
                    self._weights_status = "externally_supplied_model_status_unverified"

            if not self.model.causal:
                raise ValueError("runtime requires a causal SequenceFoundation model")
            if self.model.vocabulary_size != self.tokenizer.VOCAB_SIZE:
                raise ValueError("model vocabulary size does not match ByteTokenizer")
            if self.model.embedding.position_table.weight.shape[0] < 2:
                raise ValueError("model must support at least two context positions")

            # Warmup exercises embeddings, attention, feed-forward and output head.
            warmup_ids = (self.tokenizer.BOS_ID, self.tokenizer.BYTE_OFFSET + ord("v"))
            warmup = self.model(warmup_ids)
            if not warmup.data or not all(math.isfinite(value) for value in warmup.data):
                raise RuntimeError("model warmup produced invalid logits")
            with self._condition:
                self._state = RuntimeState.READY
                self._condition.notify_all()
            return self.snapshot()
        except Exception:
            with self._condition:
                self._state = RuntimeState.FAILED
                self._condition.notify_all()
            raise

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate one text response, enforcing queue and execution budgets."""
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        limit = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        if not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit <= self.config.max_new_tokens:
            raise ValueError("max_new_tokens must be between zero and the configured limit")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite non-negative number")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise ValueError("seed must be an integer")
        if self.state is not RuntimeState.READY:
            raise RuntimeError(f"runtime is not ready (state={self.state.value})")

        timeout = self.config.request_timeout_seconds
        if not self._queue_slots.acquire(timeout=timeout):
            raise RuntimeOverloadedError("request queue is full or queue wait timed out")
        registered = False
        execution_acquired = False
        counted = False
        started = time.perf_counter()
        try:
            with self._condition:
                if self._state is not RuntimeState.READY:
                    raise RuntimeError(f"runtime is not accepting requests (state={self._state.value})")
                self._inflight += 1
                registered = True
            if not self._execution_slots.acquire(timeout=timeout):
                raise RuntimeOverloadedError("inference capacity wait timed out")
            execution_acquired = True
            with self._condition:
                if self._state is not RuntimeState.READY:
                    raise RuntimeError(f"runtime stopped accepting requests (state={self._state.value})")
                self._active += 1
                self._requests_total += 1
                counted = True

            prompt_ids = [self.tokenizer.BOS_ID]
            prompt_ids.extend(self.tokenizer.encode(prompt, add_special_tokens=False))
            if len(prompt_ids) > self.model.embedding.position_table.weight.shape[0]:
                raise ValueError("prompt exceeds model context capacity")
            token_ids = autoregressive_generate(
                self.model,
                prompt_ids,
                max_new_tokens=limit,
                temperature=temperature,
                top_k=top_k,
                eos_token_id=self.tokenizer.EOS_ID,
                seed=seed,
                use_cache=self.config.use_kv_cache,
            )
            generated = token_ids[len(prompt_ids):]
            text = self.tokenizer.decode(generated)
            elapsed = time.perf_counter() - started
            with self._condition:
                self._tokens_generated += len(generated)
            return {
                "text": text,
                "token_ids": generated,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(generated),
                "latency_ms": round(elapsed * 1000.0, 3),
                "weights_status": self._weights_status,
            }
        except Exception:
            with self._condition:
                self._requests_failed += 1
            raise
        finally:
            if execution_acquired:
                self._execution_slots.release()
            if counted:
                with self._condition:
                    self._latency_total += time.perf_counter() - started
            if registered:
                with self._condition:
                    if counted:
                        self._active -= 1
                    self._inflight -= 1
                    if self._state is RuntimeState.STOPPING and self._inflight == 0:
                        self._state = RuntimeState.STOPPED
                    self._condition.notify_all()
            self._queue_slots.release()


    def stream_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        seed: int | None = None,
    ):
        """Yield UTF-8-safe token events while decoding, then a final event.

        This is token-by-token streaming for one request. It is not continuous
        batching; the request holds one execution slot until iteration ends.
        """
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        limit = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        if not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit <= self.config.max_new_tokens:
            raise ValueError("max_new_tokens must be between zero and the configured limit")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite non-negative number")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool)
            or not 1 <= top_k <= self.model.vocabulary_size
        ):
            raise ValueError("top_k must be between 1 and vocabulary_size")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise ValueError("seed must be an integer")
        if self.state is not RuntimeState.READY:
            raise RuntimeError(f"runtime is not ready (state={self.state.value})")

        started = time.perf_counter()
        timeout = self.config.request_timeout_seconds
        if not self._queue_slots.acquire(timeout=timeout):
            raise RuntimeOverloadedError("request queue is full or queue wait timed out")
        registered = execution_acquired = counted = False
        try:
            with self._condition:
                if self._state is not RuntimeState.READY:
                    raise RuntimeError(f"runtime is not accepting requests (state={self._state.value})")
                self._inflight += 1
                registered = True
            if not self._execution_slots.acquire(timeout=timeout):
                raise RuntimeOverloadedError("inference capacity wait timed out")
            execution_acquired = True
            with self._condition:
                if self._state is not RuntimeState.READY:
                    raise RuntimeError(f"runtime stopped accepting requests (state={self._state.value})")
                self._active += 1
                self._requests_total += 1
                counted = True

            prompt_ids = [self.tokenizer.BOS_ID]
            prompt_ids.extend(self.tokenizer.encode(prompt, add_special_tokens=False))
            if len(prompt_ids) > self.model.embedding.position_table.weight.shape[0]:
                raise ValueError("prompt exceeds model context capacity")

            rng = random.Random(seed)
            cache = SequenceKVCache() if self.config.use_kv_cache else None
            if cache is not None:
                for token in prompt_ids:
                    logits = self.model.forward_cached(token, cache)
            else:
                logits = self.model(prompt_ids)
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            generated = 0
            generated_ids = []
            for _ in range(limit):
                row = logits.data[-self.model.vocabulary_size:]
                if temperature == 0:
                    next_id = max(range(len(row)), key=lambda i: row[i])
                else:
                    scaled = [value / temperature for value in row]
                    candidates = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
                    if top_k is not None:
                        candidates = candidates[:top_k]
                    peak = max(scaled[i] for i in candidates)
                    weights = [math.exp(scaled[i] - peak) for i in candidates]
                    next_id = rng.choices(candidates, weights=weights, k=1)[0]

                generated += 1
                fragment = ""
                if self.tokenizer.BYTE_OFFSET <= next_id < self.tokenizer.VOCAB_SIZE:
                    fragment = decoder.decode(bytes([next_id - self.tokenizer.BYTE_OFFSET]), final=False)
                generated_ids.append(next_id)
                yield {
                    "event": "token", "token_id": next_id, "text": fragment,
                    "generated_tokens": generated,
                }
                if next_id == self.tokenizer.EOS_ID:
                    break

                # Maintain a bounded rolling context and rebuild cache on window slide.
                if cache is not None:
                    if len(cache.token_ids) < self.model.embedding.position_table.weight.shape[0]:
                        logits = self.model.forward_cached(next_id, cache)
                    else:
                        retained = (cache.token_ids + [next_id])[-self.model.embedding.position_table.weight.shape[0]:]
                        cache = SequenceKVCache()
                        for token in retained:
                            logits = self.model.forward_cached(token, cache)
                else:
                    context = (prompt_ids + generated_ids)[-self.model.embedding.position_table.weight.shape[0]:]
                    logits = self.model(context)

            tail = decoder.decode(b"", final=True)
            if tail:
                yield {"event": "text_flush", "token_id": None, "text": tail, "generated_tokens": generated}
            with self._condition:
                self._tokens_generated += generated
            yield {
                "event": "done", "generated_tokens": generated,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "weights_status": self._weights_status,
            }
        except GeneratorExit:
            raise
        except Exception:
            with self._condition:
                self._requests_failed += 1
            raise
        finally:
            if execution_acquired:
                self._execution_slots.release()
            if counted:
                with self._condition:
                    self._latency_total += time.perf_counter() - started
            if registered:
                with self._condition:
                    self._active -= 1
                    self._inflight -= 1
                    if self._state is RuntimeState.STOPPING and self._inflight == 0:
                        self._state = RuntimeState.STOPPED
                    self._condition.notify_all()
            self._queue_slots.release()

    def generate_batch(
        self,
        prompts: list[str] | tuple[str, ...],
        *,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generate independent prompts through the shared continuous decode path.

        Prompt prefill is currently performed request-by-request. Once prefill
        completes, decode steps are grouped by ContinuousBatchScheduler and
        executed by forward_decode_batch over a shared, request-isolated page
        pool. This is a CPU reference implementation, not a GPU throughput claim.
        """
        if not isinstance(prompts, (list, tuple)) or not prompts:
            raise ValueError("prompts must be a non-empty list or tuple")
        if any(not isinstance(prompt, str) or not prompt for prompt in prompts):
            raise ValueError("every prompt must be a non-empty string")
        if len(prompts) > self.config.max_concurrent_requests + self.config.max_pending_requests:
            raise RuntimeOverloadedError("batch exceeds configured request capacity")
        limit = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        if not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit <= self.config.max_new_tokens:
            raise ValueError("max_new_tokens must be between zero and the configured limit")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite non-negative number")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool)
            or not 1 <= top_k <= self.tokenizer.VOCAB_SIZE
        ):
            raise ValueError("top_k must be between 1 and vocabulary_size")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise ValueError("seed must be an integer")
        if self.state is not RuntimeState.READY:
            raise RuntimeError(f"runtime is not ready (state={self.state.value})")

        started = time.perf_counter()
        timeout = self.config.request_timeout_seconds
        if not self._queue_slots.acquire(timeout=timeout):
            raise RuntimeOverloadedError("request queue is full or queue wait timed out")
        execution_acquired = registered = counted = False
        shared = None
        caches: dict[str, BatchPagedSequenceKVCacheView] = {}
        try:
            with self._condition:
                if self._state is not RuntimeState.READY:
                    raise RuntimeError(f"runtime is not accepting requests (state={self._state.value})")
                self._inflight += 1
                registered = True
            if not self._execution_slots.acquire(timeout=timeout):
                raise RuntimeOverloadedError("inference capacity wait timed out")
            execution_acquired = True
            with self._condition:
                if self._state is not RuntimeState.READY:
                    raise RuntimeError(f"runtime stopped accepting requests (state={self._state.value})")
                self._active += 1
                self._requests_total += len(prompts)
                counted = True

            context_limit = self.model.embedding.position_table.weight.shape[0]
            prompt_rows = []
            for prompt in prompts:
                ids = [self.tokenizer.BOS_ID]
                ids.extend(self.tokenizer.encode(prompt, add_special_tokens=False))
                if len(ids) > context_limit:
                    raise ValueError("prompt exceeds model context capacity")
                if limit and len(ids) + limit - 1 > context_limit:
                    raise ValueError(
                        "batch generation would exceed model context capacity; "
                        "use a shorter prompt or smaller max_new_tokens"
                    )
                prompt_rows.append(ids)

            page_size = 16
            layers = len(self.model.blocks)
            heads = max(
                len(block.attention.heads) if hasattr(block.attention, "heads") else 1
                for block in self.model.blocks
            )
            pages_per_stream = (context_limit + page_size - 1) // page_size
            shared = BatchPagedKVCache(
                page_size=page_size,
                max_pages=max(1, len(prompts) * layers * heads * pages_per_stream),
                max_tokens_per_sequence=context_limit,
                max_active_requests=len(prompts),
            )
            scheduler = ContinuousBatchScheduler(
                max_batch_size=self.config.max_concurrent_requests,
                max_waiting=max(1, self.config.max_pending_requests),
            )
            rngs = {}
            generated = {f"request-{i}": [] for i in range(len(prompts))}
            logits_by_id = {}
            prompt_lengths = {}
            for index, ids in enumerate(prompt_rows):
                request_id = f"request-{index}"
                cache = BatchPagedSequenceKVCacheView(shared, request_id)
                caches[request_id] = cache
                logits = None
                if self.config.use_kv_cache:
                    for token_id in ids:
                        logits = self.model.forward_cached(token_id, cache)
                else:
                    logits = self.model(ids)
                logits_by_id[request_id] = logits
                prompt_lengths[request_id] = len(ids)
                rngs[request_id] = random.Random(None if seed is None else seed + index)

            def sample(request_id: str, logits):
                row = logits.data[-self.model.vocabulary_size:]
                if temperature == 0:
                    return max(range(len(row)), key=lambda i: row[i])
                scaled = [value / temperature for value in row]
                candidates = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
                if top_k is not None:
                    candidates = candidates[:top_k]
                peak = max(scaled[i] for i in candidates)
                weights = [math.exp(scaled[i] - peak) for i in candidates]
                return rngs[request_id].choices(candidates, weights=weights, k=1)[0]

            if limit:
                for request_id in generated:
                    next_id = sample(request_id, logits_by_id[request_id])
                    generated[request_id].append(next_id)
                    if next_id != self.tokenizer.EOS_ID and limit > 1 and self.config.use_kv_cache:
                        scheduler.submit(request_id, next_id, prompt_lengths[request_id])
                    elif next_id != self.tokenizer.EOS_ID and limit > 1:
                        # The batched decoder is cache-based; rebuild a request
                        # cache from its prompt before joining the shared decode.
                        for token_id in prompt_rows[int(request_id.split("-")[1])]:
                            self.model.forward_cached(token_id, caches[request_id])
                        scheduler.submit(request_id, next_id, prompt_lengths[request_id])

                while scheduler.snapshot()["active"] or scheduler.snapshot()["waiting"]:
                    batch = scheduler.next_batch()
                    if batch is None:
                        break
                    batch_caches = {request_id: caches[request_id] for request_id in batch.request_ids}
                    batch_logits = self.model.forward_decode_batch(batch, batch_caches)
                    for row, request_id in enumerate(batch.request_ids):
                        start = row * self.model.vocabulary_size
                        next_logits = batch_logits.data[start:start + self.model.vocabulary_size]
                        next_id = sample(request_id, type(batch_logits)(
                            tuple(next_logits), (self.model.vocabulary_size,)
                        ))
                        generated[request_id].append(next_id)
                        if next_id == self.tokenizer.EOS_ID or len(generated[request_id]) >= limit:
                            scheduler.finish(request_id)
                        else:
                            scheduler.advance(request_id, next_id)

            results = []
            total_generated = 0
            for index, prompt in enumerate(prompts):
                request_id = f"request-{index}"
                ids = generated[request_id]
                total_generated += len(ids)
                results.append({
                    "text": self.tokenizer.decode(ids),
                    "token_ids": ids,
                    "prompt_tokens": len(prompt_rows[index]),
                    "generated_tokens": len(ids),
                    "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "weights_status": self._weights_status,
                })
            with self._condition:
                self._tokens_generated += total_generated
            return results
        except Exception:
            with self._condition:
                self._requests_failed += len(prompts)
            raise
        finally:
            for cache in caches.values():
                try:
                    cache.reset()
                except Exception:
                    pass
            if execution_acquired:
                self._execution_slots.release()
            if counted:
                with self._condition:
                    self._latency_total += time.perf_counter() - started
            if registered:
                with self._condition:
                    self._active -= 1
                    self._inflight -= 1
                    if self._state is RuntimeState.STOPPING and self._inflight == 0:
                        self._state = RuntimeState.STOPPED
                    self._condition.notify_all()
            self._queue_slots.release()

    async def agenerate_batch(self, prompts, **kwargs) -> list[dict[str, Any]]:
        """Async batch API; CPU batch inference runs in a worker thread."""
        return await asyncio.to_thread(self.generate_batch, prompts, **kwargs)

    async def agenerate(self, prompt: str, **kwargs) -> dict[str, Any]:
        """Async API; CPU inference runs in a worker thread, not the event loop."""
        return await asyncio.to_thread(self.generate, prompt, **kwargs)

    def snapshot(self) -> RuntimeSnapshot:
        with self._condition:
            average = (
                self._latency_total / self._requests_total * 1000.0
                if self._requests_total else 0.0
            )
            return RuntimeSnapshot(
                state=self._state.value,
                model_type=self._model_type,
                weights_status=self._weights_status,
                model_width=self.config.model_width if self.model is None
                else self.model.embedding.token_table.weight.shape[1],
                max_sequence_length=self.config.max_sequence_length if self.model is None
                else self.model.embedding.position_table.weight.shape[0],
                num_layers=self.config.num_layers if self.model is None else len(self.model.blocks),
                max_concurrent_requests=self.config.max_concurrent_requests,
                max_pending_requests=self.config.max_pending_requests,
                requests_total=self._requests_total,
                requests_failed=self._requests_failed,
                tokens_generated=self._tokens_generated,
                active_requests=self._active,
                average_latency_ms=round(average, 3),
            )

    def close(self, *, wait: bool = True, timeout: float | None = None) -> None:
        """Stop accepting requests and optionally wait for accepted work to finish."""
        with self._condition:
            if self._state in (RuntimeState.STOPPED, RuntimeState.FAILED):
                return
            if self._state is RuntimeState.STARTING:
                raise RuntimeError("cannot close runtime while startup is in progress")
            if self._state is RuntimeState.CREATED:
                self._state = RuntimeState.STOPPED
                return
            self._state = RuntimeState.STOPPING
            if wait:
                deadline = None if timeout is None else time.monotonic() + timeout
                while self._inflight:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError("timed out waiting for inference requests to finish")
                    self._condition.wait(remaining)
            if self._inflight == 0:
                self._state = RuntimeState.STOPPED
            self._condition.notify_all()
