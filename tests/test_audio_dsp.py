import math
import pytest
from vanthex_algorithm.audio import hz_to_mel, mel_filterbank, mel_to_hz, stft

def _direct_dft(values):
    n = len(values)
    return [sum(values[t] * complex(math.cos(-2*math.pi*k*t/n),
                                    math.sin(-2*math.pi*k*t/n))
                for t in range(n)) for k in range(n)]

def test_stft_rectangular_matches_direct_dft_and_is_one_sided():
    samples = [1.0, 0.0, -1.0, 0.0]
    actual = stft(samples, 4, 4, window="rectangular")
    expected = _direct_dft([complex(x, 0) for x in samples])[:3]
    assert len(actual) == 1 and len(actual[0]) == 3
    assert [abs(x-y) for x,y in zip(actual[0], expected)] == pytest.approx([0,0,0], abs=1e-9)

def test_stft_hann_and_end_padding():
    frames = stft([1.0]*6, 4, 2, window="hann", pad_end=True)
    assert len(frames) == 3
    assert all(len(frame) == 3 for frame in frames)
    assert abs(frames[0][0]) == pytest.approx(2.0)

def test_stft_empty_short_and_invalid_inputs():
    assert stft([], 4, 2) == []
    assert stft([1,2], 4, 2) == []
    assert len(stft([1,2], 4, 2, pad_end=True)) == 1
    with pytest.raises(ValueError): stft([1], 3, 1)
    with pytest.raises(ValueError): stft([float("nan")], 2, 1)
    with pytest.raises(ValueError): stft([1], 4, 5)

def test_htk_mel_conversion_round_trip():
    for frequency in (0, 100, 440, 1000, 8000):
        assert mel_to_hz(hz_to_mel(frequency)) == pytest.approx(frequency)

def test_mel_filterbank_shape_triangles_and_range():
    filters = mel_filterbank(16000, 512, 20, f_min=40, f_max=7600)
    assert len(filters) == 20
    assert all(len(row) == 257 for row in filters)
    assert all(all(value >= 0 for value in row) for row in filters)
    assert all(any(value > 0 for value in row) for row in filters)

def test_mel_filterbank_rejects_invalid_resolution_and_ranges():
    with pytest.raises(ValueError): mel_filterbank(16000, 512, 0)
    with pytest.raises(ValueError): mel_filterbank(16000, 512, 300, f_min=0, f_max=100)
    with pytest.raises(ValueError): mel_filterbank(16000, 512, 20, f_max=9000)
