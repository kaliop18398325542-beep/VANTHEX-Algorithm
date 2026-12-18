"""Batch training loop for paired cross-modal representation learning."""
from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

from .multimodal import MODALITIES
from .multimodal_losses import cross_modal_contrastive_loss
from .multimodal_sequence import (
    MultimodalSequenceFoundation, _concat_rows,
    multimodal_sequence_parameter_registry,
)
from .training_state import load_training_state, save_training_state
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
    active_inputs = {}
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
        active_inputs.update(inputs)
    return (
        _concat_rows(tuple(anchors)),
        _concat_rows(tuple(positives)),
        model.parameters,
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
    # Keep optimizer/checkpoint vectors stable even when some modality adapters
    # are absent from this batch: inactive parameters receive explicit zero grads.
    for parameter in parameters:
        loss = loss + parameter.sum().scale(0.0)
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
    if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
            or not math.isfinite(temperature) or temperature <= 0):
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



def _multimodal_architecture(model: MultimodalSequenceFoundation) -> dict[str, object]:
    head_counts = tuple(
        block.attention.num_heads if hasattr(block.attention, "num_heads") else 1
        for block in model.blocks
    )
    feedforward_widths = tuple(block.feedforward_in.weight.shape[1] for block in model.blocks)
    return {
        "model_type": "vanthex-multimodal-sequence-v1",
        "feature_width": 16,
        "model_width": model.model_width,
        "max_sequence_length": model.max_sequence_length,
        "num_layers": len(model.blocks),
        "num_heads_per_layer": list(head_counts),
        "feedforward_widths": list(feedforward_widths),
        "modalities": ["vision", "audio", "spatial", "video"],
    }


def save_multimodal_checkpoint(
    path,
    model: MultimodalSequenceFoundation,
    optimizer,
    *,
    epoch: int,
    global_step: int,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Save model weights, optimizer moments and architecture metadata for resume."""
    details = dict(metadata or {})
    details["architecture"] = _multimodal_architecture(model)
    save_training_state(
        path, multimodal_sequence_parameter_registry(model), optimizer,
        epoch=epoch, global_step=global_step, metadata=details,
    )


def load_multimodal_checkpoint(
    path,
    model: MultimodalSequenceFoundation,
    optimizer,
) -> dict[str, object]:
    """Validate architecture, then restore multimodal parameters and optimizer."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("unable to read multimodal training checkpoint") from error
    if not isinstance(payload, dict) or payload.get("format") != "vanthex-training-state-v1":
        raise ValueError("unsupported multimodal checkpoint format")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("architecture") != _multimodal_architecture(model):
        raise ValueError("multimodal checkpoint architecture does not match model")
    return load_training_state(
        path, multimodal_sequence_parameter_registry(model), optimizer, strict=True,
    )
