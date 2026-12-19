"""Audio processing baselines and fusion adapters."""

from .vad import AudioFrame, EnergyVAD
from .adapters import speech_activity_signal

from .dsp import hz_to_mel, mel_filterbank, mel_to_hz, stft

__all__ = ["AudioFrame", "EnergyVAD", "speech_activity_signal", "stft", "hz_to_mel", "mel_to_hz", "mel_filterbank"]
