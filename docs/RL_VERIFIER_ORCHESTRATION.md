# RL / Verifier / Orchestration implementation notes

This change is an independent, dependency-free implementation of selected
mathematical and engineering primitives identified during public-source review.
It does not copy StepTronOSS source code and does not claim to reproduce its
training framework.

## Verifiers

A verifier returns a bounded scalar reward, a boolean result, a stable reason
code, and a verifier identifier. Built-ins are deliberately narrow:
- ExactMatchVerifier compares trimmed strings only.
- NumericVerifier parses Decimal values and compares absolute tolerance.

Neither verifier executes generated code or claims semantic equivalence. More
advanced symbolic, proof, process-reward, or evidence-backed verifiers require
separate explicit contracts and tests.

## RL math

- GAE accepts one reward and value per timestep, optional terminal masks, and a
  final bootstrap value.
- Advantage normalization uses population variance and maps constant batches
  to zero.
- PPO objective computes the mean clipped surrogate from old/new log
  probabilities and advantages.

These functions are reference calculations, not a differentiable tensor
backend. They do not provide a critic, optimizer, KL controller, tokenizer,
model, or training loop.

## Rollout queue

VersionedRolloutQueue is a bounded, lock-protected FIFO. Enqueue returns false
when full. Dequeue drops rollouts that are from a future policy version or
exceed max_staleness. It is process-local and in-memory; no distributed
coordination, durability, retries, checkpoint recovery, or worker lifecycle is
provided.

## Validation boundary

Unit tests cover formula examples, terminal masking, invalid values, clipping,
capacity, FIFO ordering, and stale/future version rejection. Passing these
tests does not establish model-training convergence, throughput gains,
multi-GPU correctness, or production readiness.
