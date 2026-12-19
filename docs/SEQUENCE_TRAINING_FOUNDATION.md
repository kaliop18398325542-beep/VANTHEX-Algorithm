# VANTHEX sequence training foundation

## Model mode

`SequenceFoundation` defaults to bidirectional attention for backward
compatibility. For next-token prediction, construct it with `causal=True`.
That flag enables a causal mask in every `TransformerBlock`; position *i*
can attend only to positions at or before *i*. Training samples should be
shifted pairs, for example input `[BOS, t0, t1]` and target
`[t0, t1, EOS]`.

The implementation is a CPU reference using the repository's small
reverse-mode autodiff Tensor. It currently supports one sequence at a time,
single- or multi-head attention, and a bounded learned position table. It is not a
production-scale trainer and has no GPU kernels, batching, mixed precision, distributed training, or pretrained language knowledge.

## Tokenization

`ByteTokenizer` is a deterministic UTF-8 byte tokenizer:
- PAD=0, BOS=1, EOS=2;
- byte values 0..255 map to token IDs 3..258;
- vocabulary size is 259;
- Unicode text is encoded as UTF-8 bytes, not learned words or subwords.

The versioned vocabulary specification is
`weights/vanthex_byte_tokenizer_v1.json`. Use
`ByteTokenizer.save(path)` and `ByteTokenizer.load(path)` to persist and
validate the exact format. This tokenizer is useful for a reproducible
baseline, but it is inefficient for natural-language modeling.

## Autoregressive decoding

Use `autoregressive_generate(model, prompt_ids, ...)` only with a
`SequenceFoundation(causal=True)` model. `temperature=0` is greedy;
positive temperature enables sampling, optionally restricted by `top_k`.
A seed makes sampling reproducible. Pass an EOS token ID to stop on EOS.

The decoder uses a per-layer key/value cache by default. Set
`use_cache=False` to use the reference full-prefix path. Cached and uncached
logits are tested for numerical equivalence for single- and multi-head models.
When the context window slides, the cache is rebuilt from the retained tokens
so learned absolute positions are re-indexed from zero. The cache is single
sequence, inference-only, and is not serialized into training checkpoints.

## Training and weights

Use `SequenceDataset.from_text(text, sequence_length)` to create shifted
input/target windows. `train_sequence_epoch(model, dataset, sampler, optimizer)`
trains one deterministic epoch; `evaluate_sequence` reports corpus-window
loss without updates. `sequence_parameter_registry(model)` creates stable
names for every unique model tensor, simplifying checkpoint registration.

Existing JSON model-weight artifacts in this repository are deterministic
initializations unless their metadata explicitly says they were trained. A
tokenizer vocabulary file is not a model checkpoint. No trained language-model
or pretrained weights are included by this change.

Sequence checkpoints persist model parameters, optimizer moments, epoch,
global step, and deterministic sampler state (seed, shuffle mode, epoch,
cursor). Sampler compatibility is validated before model restoration. The
high-level training helper completes one full epoch at a time; it does not
yet expose optimizer-step-level checkpoint hooks. The schedule helper is a
pure function, and global RNG state is not part of the checkpoint.


## Dataset and deterministic sampling

`SequenceDataset.from_text(text, sequence_length, stride=...)` encodes
UTF-8 bytes and creates shifted next-token windows. Each item is an
`(input_ids, target_ids)` pair with the same length. The dataset is a
single-corpus baseline; it does not yet provide packed multi-document
boundaries, streaming large-corpus I/O, or multi-sequence tensor batches.

`SequenceSampler` produces a reproducible per-epoch permutation from
`seed + epoch` and stores its cursor. Its state can be persisted together
with model parameters and optimizer moments using
`save_sequence_checkpoint` / `load_sequence_checkpoint`. The sampler state and a SHA-256 fingerprint of the tokenized corpus/window
configuration are validated before model restoration, so a same-sized but
different corpus is not silently accepted. The current
high-level training helper completes one full epoch at a time; it does not
yet expose optimizer-step-level mid-epoch checkpoint hooks. The stateful
warmup-cosine scheduler is also persisted when supplied. Global Python RNG
state is not part of the checkpoint; the sampler uses its own deterministic
epoch permutation.


## Learning-rate schedule

`WarmupCosineScheduler` applies linear warmup followed by cosine decay
before each optimizer update. Pass it to `train_sequence_epoch`; the
scheduler updates the optimizer learning rate for every sample update.
Its configuration, step counter and last applied rate are included in
sequence checkpoints when supplied, and are validated before restoration.
The stateless `linear_warmup_cosine` helper remains available for direct
learning-rate calculations.


For local corpora, `SequenceDataset.from_file(path, sequence_length)`
loads a UTF-8 text file into memory. `split_text_corpus` provides a
deterministic contiguous train/validation split before tokenization. This
baseline loader is not streaming and does not enforce document-level
boundaries; prepare corpus splits carefully to avoid cross-document leakage.


## Train a model from a local corpus

The deterministic `create_sequence_foundation(...)` factory builds a small
randomly initialized causal model. It is not pretrained. A minimal training
run is available through:

```bash
python -m vanthex_algorithm.training.cli \
  --corpus ./corpus.txt \
  --output ./vanthex-language-weights.json \
  --epochs 3 \
  --sequence-length 32
```

The CLI makes a contiguous train/validation split, trains with Adam and
warmup-cosine scheduling, evaluates validation loss, and writes both portable
JSON weights and a resumable training-state checkpoint after each epoch.
Use the same architecture, corpus split, epoch horizon, and scheduler
configuration when resuming; scheduler configuration is validated strictly.
The corpus must be supplied by the operator and should be appropriately
licensed and cleaned. The included byte tokenizer is a baseline, not an
efficient production tokenizer.

The CLI also writes `OUTPUT.tokenizer.json` next to the model weights so the
token-ID mapping used during training is preserved with the artifact.


## Multi-head attention

The sequence model factory accepts `num_heads` (default `1`). For example,
`create_sequence_foundation(model_width=32, num_heads=4)` creates four
independent attention heads with width 8, concatenates their outputs, and
applies a learned output projection. The model width must be divisible by the
head count. Every head uses the same explicit causal/bidirectional mode selected
for its TransformerBlock. The single-head default retains the original
parameter layout and behavior.

This implementation is a correctness-oriented CPU reference: it operates on
one 2-D sequence at a time and has no batch dimension, fused attention kernel,
or GPU backend. Multi-head support does not add raw image/audio/video
encoders or pretrained weights.


## Unified multimodal feature-token sequence

`create_multimodal_sequence_foundation(...)` builds a shared Transformer for
vision, audio, spatial and video feature sequences. Each present modality is
expected as a 2-D tensor `[sequence_length, 16]`; its trainable adapter projects
features to the common model width. Trainable modality-type embeddings and
local temporal-position embeddings are added before sequences are concatenated
in canonical modality order and processed jointly by shared Transformer blocks.

The model accepts a non-empty subset of modalities for inference. For training
with a subset, use `model.parameters_for(inputs)` so the optimizer receives
only active modality adapters plus shared parameters. The full
`model.parameters` property is appropriate when all four modalities are
present. `multimodal_sequence_parameter_registry(model)` includes all
parameters under stable names.

This is feature-level fusion only: upstream encoders must provide the 16-D
vision/audio/spatial/video tokens. It does not decode pixels, waveforms, point
clouds or raw video. Temporal positions restart independently for each
modality; no synchronized timestamps, padding masks, missing-frame masks or
cross-modal alignment loss are implemented. The shared Transformer is
bidirectional, not a streaming causal multimodal decoder. The current backend
remains single-sample, 2-D Tensor CPU reference code.


## Multimodal validity masks

`create_multimodal_sequence_foundation` accepts an optional
`validity_masks` mapping keyed by each supplied modality. Each mask is a
boolean/0-1 sequence with exactly the same length as that modality's feature
sequence. Missing masks default to all-valid. Invalid tokens are excluded as
attention keys, their query outputs are zeroed after each Transformer block,
and their rows are excluded from masked mean pooling:

```python
hidden = model(
    {"vision": vision_tokens, "audio": audio_tokens},
    validity_masks={"vision": (True, False, True), "audio": (True, True)},
)
pooled = model.mean_pool(
    hidden, token_mask=(True, False, True, True, True),
)
```

The concatenated token mask follows canonical modality order and must be
passed to `mean_pool` separately. An all-invalid sequence produces finite
zero hidden states; pooling an all-invalid sequence is rejected. This is
token validity masking, not timestamp alignment, padding-aware batching, or
causal streaming synchronization.


## Cross-modal timestamp alignment

The multimodal model accepts an optional `timestamps` mapping alongside
feature inputs. When supplied, it must contain one timestamp sequence for
every present modality; each sequence must match its token count, contain
finite numeric values in seconds, and be non-decreasing. All streams must use
the same clock and time unit. The model computes a shared origin from the
earliest timestamp and adds deterministic continuous Fourier time features
(periods spanning 0.01 to 100 seconds) to each token, while retaining its
learned modality-local position embedding. Equal absolute timestamps therefore
receive equal time features across modalities, even when their local token
indices differ. When timestamps are omitted, the model falls back to learned
local positions only and does not claim temporal synchronization.

Timestamp encoding provides a common temporal coordinate; it does not perform
clock-drift correction, resampling, interpolation, event matching, or learned
cross-modal alignment. Those require upstream synchronization metadata and
additional training objectives.


## Differentiable multimodal training objectives

`training.multimodal_losses` adds three scalar Tensor objectives with explicit
reverse-mode gradients:

- `cross_modal_contrastive_loss(left, right, temperature=...)`: symmetric
  paired InfoNCE. Rows at the same index are positive pairs; other rows in the
  minibatch are negatives. It uses cosine similarity and requires at least
  two non-zero paired examples.
- `feature_reconstruction_loss(predictions, targets)`: mean squared feature
  reconstruction error. Targets are constants; gradients flow to predictions.
- `temporal_smoothness_loss(sequence, timestamps)`: mean squared feature
  velocity, normalized by elapsed seconds. Timestamps must be strictly
  increasing. This is a smoothness prior and can suppress legitimate rapid
  events, so it should only be used when that inductive bias is appropriate.

These functions return differentiable scalar Tensor values rather than Python
floats. They are CPU reference implementations; no batched GPU kernels,
large-negative queues, distributed contrastive gathering, masked-target
sampling policy, or automatic loss-weight balancing is included. A trainer
must explicitly combine and weight objectives based on its task and data.


`combine_multimodal_losses(losses, weights)` composes named scalar objectives
into one differentiable training target. Weight keys must exactly match loss
keys; coefficients must be finite and non-negative, with at least one positive
coefficient. The helper does not auto-tune coefficients or normalize them.


## Typed perception-to-token bridge

The training.perception module connects current VANTHEX perception outputs
to the shared sequence model. It converts:
- vision Detection records into normalized box/score/class feature tokens;
- audio AudioFrame VAD records into RMS/activity/time feature tokens;
- spatial SpatialEntity records into normalized 3-D pose/motion/extent tokens;
- video Track records into normalized box/persistence/identity tokens.

Each encoder returns an EncodedModality containing a 16-D token sequence and
absolute timestamps in seconds. fuse_perception_features(model, modalities)
passes these into the shared model with common-clock timestamp encoding.
Image dimensions, audio sample rate, spatial normalization scales and clock
consistency are explicit inputs/assumptions.

These are deterministic feature adapters over existing symbolic/geometry/VAD
outputs, not neural image, speech, point-cloud or video backbones. The current
vision stack still requires upstream detections; audio still requires decoded
mono PCM and energy VAD; spatial still requires upstream entities/point clouds.
The feature adapters do not invent missing semantic perception.


## Paired multimodal contrastive trainer

The training.multimodal_training module provides a deterministic minibatch
trainer for paired modality examples. Each example maps modality names to
EncodedModality values. The trainer jointly runs the shared Transformer over
each example, pools the requested anchor and positive modality token ranges,
stacks pooled pairs, computes symmetric InfoNCE, and updates all active model
parameters through the existing autodiff/optimizer path.

train_multimodal_contrastive_step performs one batch update.
train_multimodal_contrastive_epoch shuffles indices with an explicit seed,
runs minibatches, and reports loss, steps, examples and dropped_examples.
A final singleton is skipped because contrastive learning requires at least
two paired examples. The current trainer is single-process CPU reference code;
it does not yet implement distributed negatives, persistent dataloaders,
gradient accumulation, mixed precision, checkpoint/resume state, or validation
retrieval metrics.


The paired trainer also exposes save_multimodal_checkpoint and
load_multimodal_checkpoint. These persist named multimodal parameters,
Adam/SGD optimizer state, epoch/global step and explicit architecture metadata
through the existing atomic JSON training-state format. Restore validates
architecture and strict parameter shapes before applying the checkpoint.
