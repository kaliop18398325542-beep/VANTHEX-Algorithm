"""Batch training loop for paired cross-modal representation learning."""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

from .multimodal import MODALITIES
from .multimodal_losses import cross_modal_contrastive_loss
from .multimodal_sequence import MultimodalSequenceFoundation, _concat_rows
from .nn import train_step
from .perception import EncodedModality
from .tensor import Tensor


def _slice_rows(value: Tensor, start: int, end: int) -> Tensor:
    if value.ndim != 2 or not 0 <= start < end <= value.shape[0]:
        raise ValueError("row slice must be a non-empty range inside a 2-D tensor")
    width = value.shape[1]
    result = Tensor(
        value.data[start * width:end * width],
        (end - start, width),
        value.requires_grad,
    )
    result._parents = (value,)

    def backward():
        if result.grad is None or not value.requires_grad:
            return
        gradient = [0.0] * len(value.data)
        gradient[start * width:end * width] = result.grad
        value._accumulate(gradient)

    result._backward = backward
    return result


def _paired_batch_embeddings(
    model: MultimodalSequenceFoundation,
    examples: Sequence[Mapping[str, EncodedModality]],
    anchor_modality: str,
    positive_modality: str,
) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
    anchors, positives = [], []
    active_modalities = set()
    for example in examples:
        if not isinstance(example, Mapping):
            raise ValueError("each example must map modality names to EncodedModality")
        if anchor_modality not in example or positive_modality not in example:
            raise ValueError("every example must contain both paired modalities")
        if any(name not in MODALITIES for name in example):
            raise ValueError("example contains an unsupported modality")
        if any(not isinstance(value, EncodedModality) for value in example.values()):
            raise ValueError("all example values must be EncodedModality instances")
        inputs = {name: item.features for name, item in example.items()}
        timestamps = {name: item.timestamps for name, item in example.items()}
        hidden = model(inputs, timestamps=timestamps)
        offset = 0
        modality_hidden = {}
        for name in MODALITIES:
            if name not in example:
                continue
            length = example[name].features.shape[0]
            modality_hidden[name] = _slice_rows(hidden, offset, offset + length)
            offset += length
        anchors.append(model.mean_pool(modality_hidden[anchor_modality]))
        positives.append(model.mean_pool(modality_hidden[positive_modality]))
        active_modalities.update(example)
    return (
        _concat_rows(tuple(anchors)),
        _concat_rows(tuple(positives)),
        model.parameters_for({name: Tensor.from_data([[0.0] * 16])
                              for name in active_modalities}),
    )


def train_multimodal_contrastive_step(
    model: MultimodalSequenceFoundation,
    examples: Sequence[Mapping[str, EncodedModality]],
    optimizer,
    *,
    anchor_modality: str = "vision",
    positive_modality: str = "audio",
    temperature: float = 0.07,
) -> float:
    """Train one paired batch with symmetric InfoNCE and update model weights."""
    if anchor_modality not in MODALITIES or positive_modality not in MODALITIES:
        raise ValueError("paired modality names must be supported modalities")
    if anchor_modality == positive_modality:
        raise ValueError("anchor and positive modalities must be different")
    if len(examples) < 2:
        raise ValueError("contrastive batch must contain at least two paired examples")
    left, right, parameters = _paired_batch_embeddings(
        model, examples, anchor_modality, positive_modality,
    )
    loss = cross_modal_contrastive_loss(left, right, temperature=temperature)
    return train_step(loss, parameters, optimizer)


def train_multimodal_contrastive_epoch(
    model: MultimodalSequenceFoundation,
    examples: Sequence[Mapping[str, EncodedModality]],
    optimizer,
    *,
    batch_size: int = 8,
    anchor_modality: str = "vision",
    positive_modality: str = "audio",
    temperature: float = 0.07,
    seed: int = 0,
) -> dict[str, float | int]:
    """Deterministically shuffle and train all complete contrastive batches.

    A final singleton is skipped because InfoNCE needs at least two pairs.
    The returned dropped_examples count makes that behavior explicit.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2:
        raise ValueError("batch_size must be an integer of at least two")
    if len(examples) < 2:
        raise ValueError("training epoch requires at least two paired examples")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    losses = []
    used = 0
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        if len(selected) < 2:
            continue
        batch = tuple(examples[index] for index in selected)
        losses.append(train_multimodal_contrastive_step(
            model, batch, optimizer,
            anchor_modality=anchor_modality,
            positive_modality=positive_modality,
            temperature=temperature,
        ))
        used += len(batch)
    if not losses:
        raise ValueError("no complete contrastive batch was available")
    return {
        "loss": sum(losses) / len(losses),
        "steps": len(losses),
        "examples": used,
        "dropped_examples": len(examples) - used,
    }
