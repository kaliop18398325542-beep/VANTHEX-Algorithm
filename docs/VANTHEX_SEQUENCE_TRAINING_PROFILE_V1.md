# VANTHEX Sequence Training Profile v1

This profile fixes the initial parameter scheme and a conservative reference training recipe for the CPU sequence model.

## Parameter initialization

The current `create_sequence_foundation` factory implements the following deterministic scheme:

| Parameter group | Initialization |
|---|---|
| Token embeddings | Gaussian, mean 0, standard deviation 0.02 |
| Position embeddings | Gaussian, mean 0, standard deviation 0.02 |
| Linear weights | Xavier uniform |
| Linear biases | Zero |
| LayerNorm scale (`gamma`) | One |
| LayerNorm bias (`beta`) | Zero |

A single seeded random stream is used by the factory. The same model shape and seed reproduce the same initial parameter values.

## Training defaults

- Optimizer: Adam
- Learning rate: 3e-4
- Betas: (0.9, 0.999)
- Epsilon: 1e-8
- Weight decay: 0.01
- Schedule: linear warmup followed by cosine decay
- Warmup: 5% of the planned optimizer steps
- Minimum learning rate: 3e-5
- Global gradient L2 norm: clipped to 1.0

The training path now applies global gradient clipping to the flattened trainable-parameter gradient vector before the optimizer update. Adam stages the candidate moments and parameter values and commits its step counter/moments only after the candidate update is finite.

## What “weights” means here

The JSON profile is an initialization/training recipe, not a pretrained checkpoint. Factory-created parameters are deterministic random initial values. They do not encode learned language knowledge. A real trained weight file must be produced by running the training loop over a defined corpus and saving a checkpoint with model parameters, optimizer moments, sampler state, scheduler state, and corpus fingerprint.

Do not load this profile as model weights and do not report the initialization as training completion.
