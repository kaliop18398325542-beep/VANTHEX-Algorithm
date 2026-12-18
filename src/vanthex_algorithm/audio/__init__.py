"""Audio processing baselines and fusion adapters."""

from .vad import AudioFrame, EnergyVAD
from .adapters import speech_activity_signal

__all__ = ["AudioFrame", "EnergyVAD", "speech_activity_signal"]
