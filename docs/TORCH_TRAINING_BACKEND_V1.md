# VANTHEX PyTorch sequence training v1

## Components

- `TorchSequenceFoundation`: causal Transformer forward/backward on PyTorch CPU/CUDA.
- `TorchSequenceTrainer`: mixed precision, token-weighted gradient accumulation,
  finite-gradient checks, global norm clipping and optimizer/scheduler updates.
- `train_torch_sequence_epoch`: one epoch over deterministic next-token batches.
- `evaluate_torch_sequence_epoch`: token-weighted validation loss and perplexity.
- `fit_torch_sequence`: epoch orchestration, validation, dataset fingerprint
  checks and epoch-boundary checkpoint/resume.

## Minimal use

```python
import torch
from vanthex_algorithm.training import (
    SequenceDataset,
    TorchSequenceTrainer,
    fit_torch_sequence,
)

# The tokenizer must match dimensions.vocabulary_size.
token_ids = student_tokenizer.encode(training_text)
train_data = SequenceDataset(tuple(token_ids), sequence_length=2048, stride=1)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)
trainer = TorchSequenceTrainer(
    model,
    optimizer,
    accumulation_steps=8,
    max_grad_norm=1.0,
    scheduler=scheduler,
    autocast_dtype=torch.bfloat16,
)

result = fit_torch_sequence(
    model,
    train_data,
    epochs=3,
    batch_size=1,
    optimizer=optimizer,
    trainer=trainer,
    checkpoint_path="vanthex-training.pt",
    seed=17,
)
```

For CUDA FP16 training, pass a CUDA GradScaler to `TorchSequenceTrainer`.
BF16 training generally does not require loss scaling. Trainable FP16/BF16
checkpoint tensors are promoted to FP32 parameters by the model builder;
inference-only models can retain FP16 parameters with `trainable=False`.

## Resume and data integrity

`fit_torch_sequence` saves checkpoints at completed epoch boundaries. The
checkpoint contains model parameters, optimizer state, optional scheduler
state, RNG state, global optimizer step, sampler state and epoch history.
On resume, the training and validation dataset fingerprints, batch size,
drop-last setting and seed are validated before the live model or optimizer
is modified. Custom metadata can be supplied to bind additional training
configuration such as tokenizer revision or corpus provenance.

This does not provide mid-epoch interruption recovery. The sampler state is
stored at the next epoch boundary; an interrupted epoch is replayed from its
last completed checkpoint.

## Boundaries

- The caller supplies token IDs and a matching tokenizer; this function does
  not download corpora or generate teacher data.
- The current dataset implementation materializes token IDs in memory.
- This is single-process training. Distributed data parallel, FSDP, tensor
  parallelism, pipeline parallelism and sharded optimizer states are not
  implemented.
- Activation checkpointing and custom fused optimizer kernels are not
  implemented.
- A training loop and checkpoint do not imply that the model has acquired
  useful language capability. Evaluate on held-out data and inspect generated
  samples before claiming model quality.
