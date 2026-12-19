"""Canonical VANTHEX Base v0.1 causal language-model architecture profile.

The profile is consumed by the integrated VanthexModel facade, the canonical
parameter registry, Safetensors initialization/loader, PyTorch inference and
training backends. This file describes architecture only; it does not claim
that random initialization is pretrained language knowledge.
"""
from __future__ import annotations

from .model_profile import (
    SequenceModelDimensions,
    estimated_weight_bytes,
    sequence_parameter_count,
)

# A moderate-size causal Transformer backbone intended as the first trainable
# VANTHEX model. ByteTokenizer can use IDs 0..255; the larger vocabulary is
# reserved for a future trained tokenizer and must not be treated as learned
# vocabulary until that tokenizer is fitted and aligned with the embeddings.
BASE_MODEL_NAME = "VANTHEX-Base"
BASE_MODEL_VERSION = "0.1"

BASE_DIMENSIONS = SequenceModelDimensions(
    vocabulary_size=32768,
    model_width=768,
    max_sequence_length=2048,
    num_layers=8,
    num_heads=12,
    feedforward_width=2048,
)

BASE_CAUSAL = True
BASE_INITIALIZATION_SEED = 20261219


def base_model_report() -> dict[str, object]:
    """Return architecture metadata without allocating model tensors."""
    parameters = sequence_parameter_count(BASE_DIMENSIONS)
    return {
        "name": BASE_MODEL_NAME,
        "version": BASE_MODEL_VERSION,
        "architecture": "causal-transformer",
        "implementation": "vanthex_algorithm.training.vanthex_model.VanthexModel",
        "parameter_layout": "sequence_parameter_layout-v1",
        "dimensions": {
            "vocabulary_size": BASE_DIMENSIONS.vocabulary_size,
            "model_width": BASE_DIMENSIONS.model_width,
            "max_sequence_length": BASE_DIMENSIONS.max_sequence_length,
            "num_layers": BASE_DIMENSIONS.num_layers,
            "num_heads": BASE_DIMENSIONS.num_heads,
            "feedforward_width": BASE_DIMENSIONS.feedforward_width,
        },
        "causal": BASE_CAUSAL,
        "initialization_seed": BASE_INITIALIZATION_SEED,
        "parameter_count": parameters,
        "fp16_weight_bytes": estimated_weight_bytes(
            BASE_DIMENSIONS, bytes_per_parameter=2
        ),
        "weights_status": "not_initialized",
        "training_status": "not_started",
    }
