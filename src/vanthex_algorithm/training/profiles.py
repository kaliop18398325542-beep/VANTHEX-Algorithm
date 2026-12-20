"""Shared named architecture profiles for VANTHEX model CLIs."""
from __future__ import annotations

from .model_profile import SequenceModelDimensions

BASE_PROFILE = "base"
MODEL_600MB_PROFILE = "600mb"
MODEL_700MB_PROFILE = "700mb"
GENESIS_15B_PROFILE = "genesis-1.5b"

MODEL_PROFILES = {
    GENESIS_15B_PROFILE: SequenceModelDimensions(32768, 1280, 4096, 82, 20, 4096),
    MODEL_600MB_PROFILE: SequenceModelDimensions(32768, 1280, 4096, 12, 20, 4096),
    BASE_PROFILE: SequenceModelDimensions(32768, 768, 2048, 8, 12, 2048),
    # Approximate FP16 inference-weight target; actual size is reported by
    # sequence_parameter_count and depends on the canonical parameter layout.
    MODEL_700MB_PROFILE: SequenceModelDimensions(32768, 1024, 2048, 22, 16, 4096),
}


def get_model_profile(name: str) -> SequenceModelDimensions:
    try:
        return MODEL_PROFILES[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown model profile {name!r}; choose one of: {', '.join(MODEL_PROFILES)}"
        ) from exc
