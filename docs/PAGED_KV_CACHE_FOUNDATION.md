# Paged KV Cache foundation

`PagedKVCache` provides a backend-neutral fixed-page allocator for
request-scoped key/value rows. It allocates pages lazily, maintains an
independent page table per sequence, rejects capacity exhaustion explicitly,
and reclaims owned pages on release.

## Model integration

- `PagedSequenceKVCache` in `training/cache.py` adapts the page allocator to
  the existing per-layer/per-head cache interface.
- `SequenceFoundation.forward_cached` accepts either the contiguous
  `SequenceKVCache` or the paged adapter.
- Each layer/head uses an independent page table. This preserves the existing
  attention implementation and makes cache storage pluggable without changing
  model weights or logits.
- The adapter exposes the same logical key/value rows to the reference
  attention path. This currently materializes Python lists on reads; it is a
  correctness bridge, not yet a memory-bandwidth optimization.
- Call `reset()` when a request ends or is cancelled. It releases every
  page and detaches the cache from its model.

## Remaining work

- Runtime configuration does not yet select the paged adapter; normal runtime
  generation still uses the contiguous cache path.
- No batched tensor kernels, continuous-batching scheduler, prefill/decode
  disaggregation, GPU kernels, quantized KV representation or distributed
  cache management are implemented.
- Do not infer throughput or memory-efficiency gains from the adapter. Run
  parity tests first, then benchmark on target hardware after the runtime
  integration and optimized read path are complete.

## Tests

Run `pytest tests/test_paged_cache.py tests/test_training_runtime.py`.


## Batch layout foundation

- `training/batch.py` defines `SequenceBatch` for ragged prompt packing:
  explicit sequence lengths, right-padding mask, per-sequence position IDs,
  and padding-efficiency counters.
- `DecodeBatch` represents one decode iteration with request IDs, next-token
  IDs and independent positions. Duplicate request IDs are rejected.
- These are validated scheduling/kernel input contracts only. The current
  transformer attention implementation does not yet consume them as a single
  batched forward pass. No continuous-batching scheduler is active.

- `Tensor.batch_matmul` now provides a 3-D [B,M,K] x [B,K,N] operation
  with reverse-mode gradients. This is a batched tensor primitive, not yet a
  batched transformer forward path; attention, normalization and KV reads
  still need batch-aware implementations.


## Batch attention reference kernel

`training/batch_attention.py` adds a correctness-first batched scaled dot-product attention primitive with
`[batch, sequence, feature]` inputs. It supports independent per-example attention,
flattened key-padding and query-padding masks, causal masking, stable softmax,
and reverse-mode gradients for Q/K/V. A query row with no visible keys returns
zeros and contributes zero gradients rather than producing NaNs.

This is a semantic batch kernel implemented with Python loops. It is not
a fused/vectorized/GPU kernel.

`SequenceFoundation.forward_decode_batch(DecodeBatch, caches)` now connects
this kernel to the causal Transformer decode path. It performs per-request
embedding lookup and cache append, batches the layer normalization, Q/K/V
projections, output projections and feed-forward operations across requests,
and pads ragged cached key/value rows with an explicit key mask for attention.
It returns one logits row per request. Cache position/history mismatches and
model identity mismatches are rejected. The implementation is a CPU reference
batch path; paged cache reads currently materialize Python rows, so it does
not establish GPU throughput or zero-copy memory benefits.


## Shared batch KV page pool

`training/batch_cache.py` introduces `BatchPagedKVCache`: a single page allocator
shared by multiple request IDs. Every request receives separate layer/head
streams, while page capacity is enforced globally across all active requests.
The manager supports bind, append, read, token-history tracking, per-request
release, active-request limits, and pool snapshots. Partial allocation is
rolled back if binding fails.

`BatchPagedSequenceKVCacheView` adapts one request in the shared pool to the
existing `SequenceFoundation.forward_cached` cache interface. Multiple views
can now run cached decoding against one global allocator while retaining
separate token histories and layer/head streams. Resetting one view releases
only that request. The reference attention path still materializes Python
lists from the page pool, so this is correctness integration, not a fused or
zero-copy batched execution path. The scheduler remains separate from serving.


## Continuous-batching scheduler foundation

`training/scheduler.py` adds `ContinuousBatchScheduler` with FIFO waiting
admission, bounded active decode batch size, bounded waiting capacity,
independent per-request token/position state, and finish/cancel lifecycle.
`next_batch()` emits a `DecodeBatch`; the serving caller must execute the
model and call `advance()` with each sampled token, or finish/cancel that
request. This separates scheduling policy from model execution.

The scheduler is synchronous and single-process. It does not yet
coordinate async request tasks, deadlines, streaming backpressure, or prefill
chunking. Its emitted `DecodeBatch` can now be executed through
`SequenceFoundation.forward_decode_batch` with a request-ID-to-cache mapping.
The async serving runtime is not yet connected to this scheduler, and
admission/cancellation still needs an end-to-end lifecycle bridge.
