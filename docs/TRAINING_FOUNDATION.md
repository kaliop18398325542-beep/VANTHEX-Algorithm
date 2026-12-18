# VANTHEX Training Foundation

This branch now contains the first connected, framework-independent training path:

1. `Tensor` stores finite scalar/1-D/2-D values and builds a reverse-mode autodiff graph.
2. Differentiable operations include same-shape add/subtract/multiply, 2-D matrix multiplication, row-bias addition, embedding lookup, sum, mean and ReLU.
3. `Linear` and `Embedding` provide minimal trainable neural-network layers.
4. `train_step` backpropagates a scalar loss and updates all supplied parameters in one optimizer call, preserving optimizer state across the complete parameter vector.
5. Existing SGD/Adam, gradient clipping, stable softmax/cross-entropy and warmup-cosine scheduling remain available.

## Deliberate limits

- Pure Python CPU reference implementation; not a high-performance tensor runtime.
- Only scalar, 1-D and 2-D tensor shapes are currently supported.
- No broadcasting except explicit 2-D row-bias addition.
- No convolution, attention, transformer, normalization, tokenizer, dataset loader, checkpoint format, mixed precision, GPU or distributed training yet.
- The caller supplies model parameters and the scalar differentiable loss. This is a training primitive, not yet a complete end-to-end model trainer.
- Optimizer state is currently flat-vector state; one training step therefore flattens all model parameters before calling the optimizer.

## Next engineering milestones

1. Add shape-safe tensor reshape/transpose and stable differentiable activation/loss operations.
2. Add LayerNorm and numerically stable attention primitives.
3. Add batch/dataset abstractions, epoch loop, evaluation and checkpoint save/restore.
4. Add finite-difference gradient checks and randomized numerical tests.
5. Introduce an optional optimized backend only after the reference implementation has reliable tests.

No claim of production readiness or general intelligence is made by these primitives.
