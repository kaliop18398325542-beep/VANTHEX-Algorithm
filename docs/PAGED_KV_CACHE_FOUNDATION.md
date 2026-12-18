# Paged KV Cache foundation

The `PagedKVCache` module provides a backend-neutral fixed-page allocator for
request-scoped key/value rows. It allocates pages lazily, maintains an
independent page table per request, rejects capacity exhaustion explicitly,
and reclaims all owned pages on release.

## Current boundary

- Implemented: page allocation, token-to-page addressing, ordered reads,
  per-request isolation, explicit exhaustion, lifecycle cleanup and snapshots.
- Not yet integrated: `SequenceFoundation.forward_cached` still uses its
  original per-sequence `SequenceKVCache`. The new allocator stores opaque
  per-token payloads and does not yet pack model layers/heads into pages.
- Not yet implemented: batch tensor kernels, continuous-batching scheduler,
  prefill/decode disaggregation, GPU kernels or distributed cache management.

## Tests

Run `pytest tests/test_paged_cache.py tests/test_training_runtime.py`.

The allocator is a foundation for the next model-adapter step, not a claim of
inference speedup. Benchmarking must happen after integration on target hardware.
