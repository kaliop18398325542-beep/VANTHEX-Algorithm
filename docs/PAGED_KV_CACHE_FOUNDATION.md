# Paged KV Cache and Continuous Batching Foundation

## Paged KV cache

`PagedKVCache` provides a backend-neutral fixed-page allocator for
request-scoped key/value rows. It allocates pages lazily, maintains an
independent page table per sequence, rejects capacity exhaustion explicitly,
and reclaims owned pages on release.

- `PagedSequenceKVCache` adapts the page allocator to the existing per-layer
  and per-head cache interface.
- `SequenceFoundation.forward_cached` accepts contiguous and paged cache
  adapters.
- Each layer/head uses an independent page table. The adapter preserves the
  existing attention semantics without changing model weights.
- Reads currently materialize Python lists. This is a correctness bridge, not
  a memory-bandwidth optimization.
- Call `reset()` when a request ends or is cancelled to release owned pages.

## Batch primitives

- `training/batch.py` defines `SequenceBatch` for ragged prompt packing:
  sequence lengths, right-padding masks, per-sequence positions, and
  padding-efficiency counters.
- `DecodeBatch` represents one decode iteration with request IDs, next-token
  IDs, and independent positions. Duplicate request IDs are rejected.
- `Tensor.batch_matmul` provides a 3-D [B,M,K] x [B,K,N] operation with
  reverse-mode gradients.
- `training/batch_attention.py` provides a correctness-first batched
  scaled-dot-product attention primitive. It supports independent per-example
  attention, key/query masks, causal masking, stable softmax, and Q/K/V
  gradients. Fully masked query rows return zeros.

These are CPU/Python reference implementations. They are not fused,
vectorized, or GPU kernels.

## Shared batch KV page pool

`training/batch_cache.py` provides `BatchPagedKVCache`, a shared page
allocator for multiple request IDs. Each request has independent layer/head
streams while page capacity is enforced globally. The manager supports bind,
append, read, token-history tracking, per-request release, active-request
limits, and pool snapshots.

`BatchPagedSequenceKVCacheView` adapts one request in the shared pool to the
existing sequence cache interface. Resetting one view releases only that
request and does not disturb peers.

## Batched cached decode

`SequenceFoundation.forward_decode_batch(DecodeBatch, caches)` connects the
batch primitives to the causal Transformer decode path.

- Performs one embedding lookup per active request.
- Batches layer normalization, Q/K/V projections, output projections, and
  feed-forward operations across requests.
- Pads ragged cached key/value rows and applies an explicit per-request key
  mask so one request cannot attend to another request's cache.
- Returns one logits row per request.
- Rejects model-identity mismatches, position/history inconsistencies, invalid cache layer/head layouts, and inconsistent KV stream lengths/row widths during a preflight pass.
- Preflight validates every request before any new KV row is appended, preventing a malformed peer cache from partially advancing otherwise healthy requests.
- Appends token history after the batched model computation succeeds.

The current implementation is a CPU reference batch path. Paged cache reads
still materialize Python rows, so no GPU throughput, zero-copy, or production
latency improvement is claimed. This decode API is an inference path and does
not replace the gradient-enabled training forward pass.

## Continuous-batching scheduler

`training/scheduler.py` provides `ContinuousBatchScheduler` with FIFO waiting
admission, bounded active batch size, bounded waiting capacity, independent
per-request token/position state, and finish/cancel lifecycle. Its
`next_batch()` emits a `DecodeBatch`; a caller executes the model and reports
sampled tokens through `advance()`.

The scheduler remains synchronous and single-process. It is not yet connected
to the async serving runtime. Async request coordination, request deadlines,
streaming backpressure, cancellation-to-cache-release guarantees, and prefill
chunking remain integration work.

## Validation and remaining work

The batch decode parity tests compare ragged multi-request output against
independent cached decoding. Scheduler-to-runtime end-to-end lifecycle tests
are still required before describing continuous batching as serving-ready.

Runtime configuration does not yet select the paged adapter by default.
There are no GPU kernels, quantized KV representation, distributed cache
management, or prefill/decode disaggregation in this implementation.

Run:

```bash
pytest tests/test_paged_cache.py tests/test_training_runtime.py
```

Benchmark on target hardware only after the serving integration and optimized
cache read path are complete. Do not infer throughput or memory-efficiency
gains from correctness tests.
