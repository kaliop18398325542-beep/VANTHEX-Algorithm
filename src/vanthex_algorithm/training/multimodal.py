"""Multimodal VANTHEX foundation model assembled from trainable linear blocks.

This is a small feature-level reference architecture, not a pretrained LLM or
raw-media encoder. Each modality must be converted to a 16-D feature vector
by an upstream vision/audio/spatial/video encoder.
"""
from __future__ import annotations

from pathlib import Path
from .nn import Linear
from .tensor import Tensor
from .weights import ParameterRegistry
from .checkpoint import load_weights


MODALITIES = ("vision", "audio", "spatial", "video")
FEATURE_WIDTH = 16
LATENT_WIDTH = 16
FUSION_WIDTH = 32


class MultimodalFoundation:
    """Four modality adapters -> shared fusion MLP -> 16-D shared representation."""

    def __init__(self, branches: dict[str, Linear], fusion: Linear, output: Linear):
        if set(branches) != set(MODALITIES):
            raise ValueError("branches must define vision, audio, spatial and video")
        self.branches = dict(branches)
        self.fusion = fusion
        self.output = output

    @property
    def parameters(self):
        values = []
        for modality in MODALITIES:
            values.extend(self.branches[modality].parameters)
        values.extend(self.fusion.parameters)
        values.extend(self.output.parameters)
        return tuple(values)

    def __call__(self, inputs: dict[str, Tensor]) -> Tensor:
        if not isinstance(inputs, dict) or set(inputs) != set(MODALITIES):
            raise ValueError("inputs must contain exactly vision, audio, spatial and video")
        encoded = []
        batch = None
        for modality in MODALITIES:
            value = inputs[modality]
            if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[1] != FEATURE_WIDTH:
                raise ValueError(f"{modality} input must have shape [batch, {FEATURE_WIDTH}]")
            if batch is None:
                batch = value.shape[0]
            elif value.shape[0] != batch:
                raise ValueError("all modality inputs must share the same batch size")
            encoded.append(self.branches[modality](value).relu())
        fused = Tensor.concat_columns(encoded)
        return self.output(self.fusion(fused).relu())


def load_multimodal_foundation(checkpoint_path=None):
    """Load committed 4-branch initial weights and return model, registry, metadata."""
    path = Path(checkpoint_path) if checkpoint_path is not None else (
        Path(__file__).resolve().parents[3] / "weights" / "vanthex_multimodal_v1.json"
    )
    registry = ParameterRegistry()
    branches = {}
    for modality in MODALITIES:
        weight = registry.register(
            f"{modality}.weight", Tensor((0.0,) * (FEATURE_WIDTH * LATENT_WIDTH),
                (FEATURE_WIDTH, LATENT_WIDTH), True)
        )
        bias = registry.register(
            f"{modality}.bias", Tensor((0.0,) * LATENT_WIDTH, (LATENT_WIDTH,), True)
        )
        branches[modality] = Linear(weight, bias)
    fusion_weight = registry.register(
        "fusion.weight", Tensor((0.0,) * (4 * LATENT_WIDTH * FUSION_WIDTH),
            (4 * LATENT_WIDTH, FUSION_WIDTH), True)
    )
    fusion_bias = registry.register(
        "fusion.bias", Tensor((0.0,) * FUSION_WIDTH, (FUSION_WIDTH,), True)
    )
    output_weight = registry.register(
        "output.weight", Tensor((0.0,) * (FUSION_WIDTH * LATENT_WIDTH),
            (FUSION_WIDTH, LATENT_WIDTH), True)
    )
    output_bias = registry.register(
        "output.bias", Tensor((0.0,) * LATENT_WIDTH, (LATENT_WIDTH,), True)
    )
    metadata = load_weights(path, registry, strict=True)
    return MultimodalFoundation(branches, Linear(fusion_weight, fusion_bias),
                                Linear(output_weight, output_bias)), registry, metadata
