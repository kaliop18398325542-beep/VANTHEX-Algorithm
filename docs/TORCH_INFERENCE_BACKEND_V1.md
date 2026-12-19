# VANTHEX PyTorch incremental inference v1

## Scope

`training.torch_inference` adds an accelerator-capable inference path for
`TorchSequenceFoundation`. Unlike the pure-Python reference runtime, it uses
PyTorch tensor operations and supports the device on which the model weights
are loaded (CPU or CUDA, subject to PyTorch support). The full-sequence model
forward uses PyTorch scaled-dot-product attention, allowing PyTorch to select
an available optimized or fused attention kernel. Incremental decode uses
request-local cached K/V tensors.

## KV-cache semantics

- Each generation call owns a separate `TorchKVCache`.
- Keys and values are stored per transformer layer and attention head.
- `torch_forward_cached(model, token_id, cache)` consumes exactly one token
  at the next absolute position and returns next-token logits.
- Cache ownership is bound to the model instance; cross-model reuse is rejected.
- Context overflow is rejected rather than silently dropping old tokens.
- `cache.reset()` releases references to cached tensors and clears token history.

For each prefix, cached logits are tested against the final-position logits
from a full causal forward pass. The cache is request-local and is not shared
between concurrent generation calls.

## Generation API

```python
from vanthex_algorithm.training import generate_torch_sequence

result = generate_torch_sequence(
    model,
    prompt_token_ids=[1, 42, 19],
    max_new_tokens=128,
    eos_token_id=2,
    temperature=0.7,
    top_k=40,
    seed=1234,
)
print(result["token_ids"])
```

Greedy decoding is selected with `temperature=0`. Sampling supports
temperature and optional top-k filtering with a reproducible per-call seed.
The model's prior train/eval mode is restored after generation, and inference
runs under `torch.inference_mode()`.

## Fixed-batch decode

`generate_torch_batch` runs a fixed group of prompts together. Each prompt
retains an independent KV cache and sampling RNG stream; different prompt
lengths are supported by padding only the current attention operation. The
persistent caches remain unpadded and isolated. `torch_forward_cached_batch`
is also available when a caller owns its own decode scheduler.

```python
from vanthex_algorithm.training import generate_torch_batch

results = generate_torch_batch(
    model,
    prompt_token_ids=[[1, 42], [1, 19, 20]],
    max_new_tokens=64,
    temperature=0,
)
```

This is fixed-batch decode, not continuous admission: it does not merge new
requests arriving during an active batch or provide streaming backpressure.

## Current limits

- One sequence per KV cache; fixed-batch decode is available, but not dynamic continuous admission.
- No speculative decoding, paged GPU KV allocator, tensor/expert parallelism,
  CUDA graph capture, or quantized cache. Incremental one-token decode currently
  uses explicit PyTorch matmul/softmax operations rather than a fused decode kernel.
- The model architecture remains VANTHEX's current learned-position,
  LayerNorm, ReLU causal Transformer; this is not a DeepSeek architecture clone.
- This code provides inference mechanics only. It does not create trained
  weights. Meaningful generation requires a trained, architecture-compatible
  checkpoint and a matching tokenizer.
