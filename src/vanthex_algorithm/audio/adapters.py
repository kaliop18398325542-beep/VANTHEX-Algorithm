"""Audio feature adapters for the multi-domain fusion core."""
from __future__ import annotations

from collections.abc import Sequence

from vanthex_algorithm.core.fusion import Signal
from .vad import AudioFrame


def speech_activity_signal(
    candidate_id: str,
    frames: Sequence[AudioFrame],
    *,
    feature: str = "speech_activity",
    confidence: float = 1.0,
) -> Signal:
    """Convert VAD frame decisions into a [0, 1] speech-activity feature."""
    if not candidate_id or not feature:
        raise ValueError("candidate_id and feature must be non-empty")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be within [0, 1]")
    if not frames:
        raise ValueError("at least one analyzed frame is required")
    ratio = sum(frame.speech for frame in frames) / len(frames)
    return Signal(candidate_id, feature, ratio, confidence)
