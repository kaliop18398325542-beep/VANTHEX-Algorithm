# VANTHEX Runtime v0.1

This runtime stage adds a real process startup path for the existing
SequenceFoundation reference model. It borrows systems principles from
large-model serving stacks—explicit lifecycle, warmup, bounded admission,
separate queue/execution capacity, per-request KV cache ownership, health
metrics and graceful shutdown—without claiming DeepSeek-equivalent hardware
kernels or distributed serving.

## What is implemented

- Lifecycle: created -> starting -> ready -> stopping -> stopped; startup
  failures enter failed.
- Startup: deterministic model construction, strict named-weight loading and
  a warmup forward pass before readiness.
- Weight provenance: untrained random initialization is refused by default.
  The --allow-untrained option explicitly enables smoke-test mode and is
  reported in health and generation responses.
- Admission control: bounded total request slots and bounded concurrent
  execution. Requests are rejected after their configured wait budget.
- Isolation: every generation call creates its own local KV cache through the
  existing autoregressive decoder; request token/cache state is not shared.
- Async integration: agenerate moves CPU inference to a worker thread so it
  does not block the caller's asyncio event loop.
- Operations: GET /health reports lifecycle, weight status, active work,
  request failures, generated tokens and average latency; POST /generate
  provides a JSON inference endpoint.
- Shutdown: stop admission and wait for accepted inference work to finish.

## Train weights first

The runtime expects the existing VANTHEX named-weight JSON format. The default
architecture intentionally matches the current training CLI defaults.

~~~bash
python -m pip install -e .
python -m vanthex_algorithm.training.cli \
  --corpus ./corpus.txt \
  --output ./artifacts/vanthex-causal.json \
  --epochs 10 \
  --sequence-length 32 \
  --model-width 32 \
  --layers 2 \
  --feedforward-width 64 \
  --num-heads 1
~~~

The resulting model is trained only on the supplied corpus. It is not a
general-purpose pretrained language model. Keep the generated tokenizer file
beside the weights for reproducibility.

## Start the runtime

~~~bash
vanthex-runtime \
  --weights ./artifacts/vanthex-causal.json \
  --host 127.0.0.1 \
  --port 8765 \
  --max-concurrent-requests 1 \
  --max-pending-requests 8 \
  --max-new-tokens 32
~~~

The startup architecture must match the training architecture. Override
--model-width, --max-sequence-length, --layers, --feedforward-width and
--num-heads when the training command used non-default values. The current training CLI uses
one attention head by default. If training uses a different --num-heads value, pass the same value to the runtime --num-heads option.

## Smoke-test mode (not production inference)

~~~bash
vanthex-runtime --allow-untrained --host 127.0.0.1 --port 8765
~~~

This proves startup and serving mechanics only. Randomly initialized weights
do not contain learned language capability and generated text is not expected
to be meaningful.

## API

Health:

~~~bash
curl http://127.0.0.1:8765/health
~~~

Generation:

~~~bash
curl -X POST http://127.0.0.1:8765/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"你好","max_new_tokens":16,"temperature":0}'
~~~

## Current limits

- CPU-only pure-Python reference tensor backend; no CUDA/ROCm/Ascend kernels.
- Single process and one model replica; no distributed expert parallelism,
  prefill/decode disaggregation or multi-node scheduler. Continuous batching is
  available only inside an explicit generate_batch(...) call; separate HTTP
  requests are not dynamically merged into a shared decode batch.
- The existing model is a small causal Transformer, not a CED/MoE/Engram model.
- The /generate endpoint returns after decoding; /generate/stream provides
  incremental NDJSON token delivery.
- The queue is bounded but not a priority/fairness scheduler.
- Runtime loading currently consumes named model weights; it does not restore
  optimizer state or resume training.
- The current byte tokenizer is a deterministic UTF-8 byte mapping, not a
  learned subword tokenizer.

These limits are explicit so operational readiness is not confused with
model quality or large-scale inference throughput.


## Token streaming

The runtime also exposes a newline-delimited JSON stream. Each line is one
event; token text is decoded incrementally so multi-byte UTF-8 characters are
not split into invalid fragments.

~~~bash
curl -N -X POST http://127.0.0.1:8765/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"你好","max_new_tokens":16,"temperature":0}'
~~~

Events use event=token while decoding and event=done at completion. The stream
holds one configured execution slot until it is exhausted or closed. This is incremental delivery for one request stream; it does not yet share a
decode scheduler with other simultaneous HTTP streams.


## Benchmark KV cache and streaming latency

Run the same prompt and trained weights with KV caching enabled and disabled:

~~~bash
vanthex-runtime-benchmark \
  --weights ./artifacts/vanthex-causal.json \
  --prompt "VANTHEX runtime benchmark" \
  --warmup 2 \
  --repeats 10 \
  --max-new-tokens 32
~~~

The JSON report includes environment metadata, tokens/sec, time-to-first-token
(TTFT), inter-token latency, and p50/p95 request latency. Compare results only
on the same host, model weights, prompt, and runtime settings. This benchmark
is a baseline tool, not a claim that KV caching always improves this small
CPU reference model.

## Continuous batch decode integration

The runtime now exposes `generate_batch(...)` and `agenerate_batch(...)`.
The synchronous batch path performs prompt prefill per request, then submits
the first sampled token for each unfinished request to
`ContinuousBatchScheduler`. Each scheduler step is executed by
`SequenceFoundation.forward_decode_batch` against request-isolated views over
one shared `BatchPagedKVCache` page pool.

The batch API preserves request ordering in its returned list, samples each
request with an independent RNG stream, and releases every request cache view
in a `finally` block. The asynchronous API delegates the CPU reference
implementation to a worker thread so it does not block the asyncio event loop.

Current limitations:
- Prompt prefill is still request-by-request; only decode steps are batched.
- One batch call owns one runtime execution slot. It does not yet dynamically
  merge requests arriving from separate concurrent HTTP calls.
- Context overflow is rejected rather than handled with a rolling batch cache.
- Both KV-cache and no-KV-cache prompt modes are covered: the latter performs full-context prefill, then seeds request-local KV state before entering batched decode.
- The implementation uses pure-Python CPU kernels; no GPU/fused-kernel
  throughput claim is made.
- Streaming backpressure and per-client disconnect cancellation are not yet
  integrated with the shared batch coordinator.
