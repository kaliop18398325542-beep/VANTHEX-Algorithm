"""Dependency-free audio signal primitives."""
from .dsp import hz_to_mel, mel_filterbank, mel_to_hz, stft
__all__ = ["stft", "hz_to_mel", "mel_to_hz", "mel_filterbank"]
