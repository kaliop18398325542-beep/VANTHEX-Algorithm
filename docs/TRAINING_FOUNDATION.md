# VANTHEX Training Foundation

This branch contains an experimental framework-independent CPU training foundation.

## Differentiable compute

1. `Tensor` supports finite scalar/1-D/2-D values and reverse-mode autodiff.
2. Operations include same-shape add/subtract/multiply, 2-D matrix multiplication, row-bias addition, embedding lookup, sum, mean and ReLU.
3. `Linear` and `Embedding` provide minimal trainable layers.
4. `train_step` backpropagates a scalar loss and updates the supplied parameter vector in one optimizer call.

## Model weights and parameters

- Deterministic seeded initializers: zeros, ones, normal, uniform, Xavier uniform/normal and He uniform/normal.
- `ParameterRegistry` registers stable named parameters, exposes trainable-only views, freezes/unfreezes parameters, and validates state loading before applying it.
- `save_weights` / `load_weights` use a versioned JSON format and atomic file replacement. The format stores parameter names, shapes, values and caller-supplied metadata. It does not use executable pickle.
- Xavier is intended for sigmoid/tanh-like activations; He is intended for ReLU-family activations. Initializer choice must match layer fan-in/fan-out and activation.
- A checkpoint currently stores model weights and metadata only. Optimizer moments, scheduler state, RNG state, data cursor and full training-resume state are not yet included.

## Deliberate limits

- Pure Python CPU reference implementation; not a high-performance tensor runtime.
- Only scalar, 1-D and 2-D tensor shapes are supported.
- No general broadcasting, convolution, multi-head attention, causal masking, tokenizer/vocabulary pipeline, dataset loader, mixed precision, GPU or distributed training yet. A basic single-head self-attention layer, feature LayerNorm and a minimal residual TransformerBlock are now present.
- The caller supplies model parameters and a differentiable scalar loss. This is not yet a complete end-to-end model trainer.
- Optimizer state is currently flat-vector state; each model update flattens the selected parameters into one vector.

## Next engineering milestones

1. Add LayerNorm and numerically stable differentiable attention primitives.
2. Add batch/dataset abstractions, epoch loop, evaluation and complete training-state checkpoints.
3. Add finite-difference gradient checks and randomized numerical tests.
4. Introduce an optional optimized backend only after the reference implementation has reliable tests.

No claim of production readiness or general intelligence is made by these primitives.


## Committed starter model weights

The repository includes `weights/vanthex_starter_v1.json`: a concrete, deterministic 808-parameter starter MLP (16 input features -> 32 ReLU hidden features -> 8 output features). `load_starter_model()` loads the exact committed values and returns the encoder, head, parameter registry and metadata; `relu_model()` runs its forward pass.

**These values are seeded initial parameters, not pretrained weights.** They contain no learned language, vision, audio or spatial knowledge. The 16/32/8 dimensions are a small reference architecture selected because the repository does not yet define a production model's vocabulary, hidden width, modality encoders or output heads. Replace this starter once the actual model architecture and training corpus are defined.


## Multimodal foundation architecture v1

The experimental `MultimodalFoundation` has four feature-level branches (vision, audio, spatial, video), each mapping 16 input features to 16 latent features. Their concatenated 64-D representation passes through a 64 -> 32 ReLU fusion layer and a 32 -> 16 shared output projection. The committed checkpoint `weights/vanthex_multimodal_v1.json` contains 3,696 deterministic initial parameters.

This is a trainable architectural scaffold. It does **not** decode raw pixels, waveforms, point clouds or video frames: upstream modality encoders must supply 16-D features. Its 16-D output is a shared latent representation, not language tokens or generated answers. The weights are seeded initialization only, not learned or pretrained parameters.
