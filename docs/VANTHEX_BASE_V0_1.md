# VANTHEX Base v0.1

## Purpose

VANTHEX Base v0.1 is the first text-only causal Transformer backbone. The
architecture is defined independently of the later vision, audio, spatial,
memory, and tool modules. Those modules can be integrated after the base
runtime and training pipeline are stable.

## Architecture

| Field | Value |
|---|---:|
| Architecture | Causal Transformer |
| Vocabulary capacity | 32,768 |
| Model width | 768 |
| Transformer blocks | 8 |
| Attention heads | 12 |
| Feed-forward width | 2,048 |
| Maximum sequence length | 2,048 |
| Parameters | 96,448,512 |
| Raw FP16 parameter storage | 192,897,024 bytes (about 184 MiB) |

The parameter count is derived from the repository's
`sequence_parameter_layout` for these dimensions. It excludes optimizer
states, gradients, activations, allocator overhead, and checkpoint metadata.

## Important status boundary

This commit adds an architecture profile only. It does **not** contain trained
weights, pretrained knowledge, or a completed training run. The model must be
initialized using the repository's matching Safetensors layout, trained on an
approved corpus, and evaluated before it can be described as a trained
language model.

The current byte tokenizer only addresses token IDs 0–255. The 32,768-token
embedding capacity is reserved for a future tokenizer; do not claim that the
full vocabulary has been learned until a tokenizer is trained and its IDs are
aligned with the model embeddings.

## Entry point

The profile is defined in
`src/vanthex_algorithm/training/base_model.py`:

- `BASE_DIMENSIONS`
- `BASE_CAUSAL`
- `base_model_report()`

The GPU training step is intentionally deferred until the connected server
interface is available again. No server-side training process is implied by
this architecture commit.
