"""Dependency-free audio DSP primitives: radix-2 STFT and Mel filters."""
from __future__ import annotations
import math
from collections.abc import Sequence

def _finite_samples(samples: Sequence[float]) -> list[float]:
    values = [float(value) for value in samples]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("audio samples must be finite")
    return values

def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0

def _fft_radix2(values: list[complex]) -> list[complex]:
    """Unnormalized forward radix-2 FFT; input length must be a power of two."""
    n = len(values)
    if not _is_power_of_two(n):
        raise ValueError("FFT length must be a power of two")
    data = list(values)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            data[i], data[j] = data[j], data[i]
    length = 2
    while length <= n:
        angle = -2.0 * math.pi / length
        root = complex(math.cos(angle), math.sin(angle))
        half = length // 2
        for start in range(0, n, length):
            factor = 1.0 + 0.0j
            for offset in range(half):
                even = data[start + offset]
                odd = factor * data[start + offset + half]
                data[start + offset] = even + odd
                data[start + offset + half] = even - odd
                factor *= root
        length *= 2
    return data

def _window_values(frame_size: int, window: str) -> list[float]:
    if window == "rectangular":
        return [1.0] * frame_size
    if window == "hann":
        if frame_size == 1:
            return [1.0]
        return [0.5 - 0.5 * math.cos(2.0 * math.pi * i / frame_size)
                for i in range(frame_size)]
    raise ValueError("window must be 'hann' or 'rectangular'")

def stft(samples: Sequence[float], frame_size: int, hop_size: int, *,
         window: str = "hann", pad_end: bool = False) -> list[list[complex]]:
    """Return one-sided complex STFT frames; no centering or amplitude normalization."""
    if not isinstance(frame_size, int) or isinstance(frame_size, bool) or not _is_power_of_two(frame_size):
        raise ValueError("frame_size must be a positive power of two")
    if not isinstance(hop_size, int) or isinstance(hop_size, bool) or not 1 <= hop_size <= frame_size:
        raise ValueError("hop_size must be an integer in [1, frame_size]")
    values = _finite_samples(samples)
    if not values:
        return []
    window_values = _window_values(frame_size, window)
    starts = range(0, len(values), hop_size) if pad_end else range(
        0, max(0, len(values) - frame_size + 1), hop_size)
    result: list[list[complex]] = []
    for start in starts:
        frame = values[start:start + frame_size]
        if len(frame) < frame_size:
            frame += [0.0] * (frame_size - len(frame))
        spectrum = _fft_radix2([complex(frame[i] * window_values[i], 0.0)
                                for i in range(frame_size)])
        result.append(spectrum[:frame_size // 2 + 1])
    return result

def hz_to_mel(frequency: float) -> float:
    """HTK mel scale."""
    value = float(frequency)
    if not math.isfinite(value) or value < 0:
        raise ValueError("frequency must be finite and non-negative")
    return 2595.0 * math.log10(1.0 + value / 700.0)

def mel_to_hz(mel: float) -> float:
    value = float(mel)
    if not math.isfinite(value) or value < 0:
        raise ValueError("mel must be finite and non-negative")
    return 700.0 * (10.0 ** (value / 2595.0) - 1.0)

def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, *,
                   f_min: float = 0.0, f_max: float | None = None) -> list[list[float]]:
    """Create triangular HTK-mel filters over one-sided FFT-bin frequencies."""
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if not isinstance(n_fft, int) or isinstance(n_fft, bool) or not _is_power_of_two(n_fft):
        raise ValueError("n_fft must be a positive power of two")
    if not isinstance(n_mels, int) or isinstance(n_mels, bool) or n_mels <= 0:
        raise ValueError("n_mels must be a positive integer")
    low = float(f_min)
    high = sample_rate / 2.0 if f_max is None else float(f_max)
    if not math.isfinite(low) or not math.isfinite(high) or low < 0 or high <= low or high > sample_rate / 2:
        raise ValueError("frequency range must satisfy 0 <= f_min < f_max <= Nyquist")
    mel_low, mel_high = hz_to_mel(low), hz_to_mel(high)
    points = [mel_to_hz(mel_low + (mel_high-mel_low)*i/(n_mels+1))
              for i in range(n_mels+2)]
    bin_hz = sample_rate / n_fft
    filters: list[list[float]] = []
    for band in range(n_mels):
        left, center, right = points[band:band+3]
        weights = []
        for index in range(n_fft//2+1):
            frequency = index * bin_hz
            if left <= frequency <= center and center > left:
                weight = (frequency-left)/(center-left)
            elif center < frequency <= right and right > center:
                weight = (right-frequency)/(right-center)
            else:
                weight = 0.0
            weights.append(max(0.0, weight))
        if not any(weight > 0 for weight in weights):
            raise ValueError("n_mels/frequency range is too fine for this FFT resolution")
        filters.append(weights)
    return filters
