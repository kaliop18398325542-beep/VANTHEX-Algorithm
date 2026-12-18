"""Dependency-free short-time energy voice activity detection baseline.

Input samples are normalized mono PCM floats in [-1, 1]. This is a simple
energy VAD baseline, not a neural speech recognizer or noise-robust production
VAD. Use it as an interpretable signal source for downstream fusion.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence


@dataclass(frozen=True)
class AudioFrame:
    start_sample: int
    end_sample: int
    rms: float
    speech: bool


class EnergyVAD:
    """Frame RMS threshold VAD with configurable hangover."""

    def __init__(
        self,
        *,
        threshold: float = 0.02,
        frame_size: int = 320,
        hop_size: int | None = None,
        hangover_frames: int = 2,
    ) -> None:
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("threshold must be finite and within (0, 1]")
        if isinstance(frame_size, bool) or not isinstance(frame_size, int) or frame_size < 1:
            raise ValueError("frame_size must be a positive integer")
        actual_hop = frame_size if hop_size is None else hop_size
        if isinstance(actual_hop, bool) or not isinstance(actual_hop, int) or actual_hop < 1:
            raise ValueError("hop_size must be a positive integer")
        if isinstance(hangover_frames, bool) or not isinstance(hangover_frames, int) or hangover_frames < 0:
            raise ValueError("hangover_frames must be a non-negative integer")
        self.threshold = float(threshold)
        self.frame_size = frame_size
        self.hop_size = actual_hop
        self.hangover_frames = hangover_frames

    def analyze(self, samples: Sequence[float]) -> tuple[AudioFrame, ...]:
        """Analyze overlapping or disjoint frames; include a final partial frame."""
        values = [float(sample) for sample in samples]
        if any(not math.isfinite(sample) or abs(sample) > 1 for sample in values):
            raise ValueError("samples must be finite normalized PCM values in [-1, 1]")
        frames: list[AudioFrame] = []
        hangover = 0
        for start in range(0, len(values), self.hop_size):
            frame = values[start:start + self.frame_size]
            if not frame:
                continue
            rms = math.sqrt(sum(sample * sample for sample in frame) / len(frame))
            if rms >= self.threshold:
                speech = True
                hangover = self.hangover_frames
            elif hangover > 0:
                speech = True
                hangover -= 1
            else:
                speech = False
            frames.append(AudioFrame(start, start + len(frame), rms, speech))
        return tuple(frames)

    def speech_ratio(self, samples: Sequence[float]) -> float:
        """Return the fraction of analyzed frames classified as speech."""
        frames = self.analyze(samples)
        if not frames:
            return 0.0
        return sum(frame.speech for frame in frames) / len(frames)
