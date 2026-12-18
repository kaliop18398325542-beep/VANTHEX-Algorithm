import math

import pytest

from vanthex_algorithm import FeatureSpec, MultiDomainFusion
from vanthex_algorithm.audio import EnergyVAD, speech_activity_signal


def test_energy_vad_detects_tone_and_silence():
    vad = EnergyVAD(threshold=0.05, frame_size=8, hangover_frames=0)
    samples = [0.0] * 8 + [0.2] * 8
    frames = vad.analyze(samples)
    assert [frame.speech for frame in frames] == [False, True]
    assert frames[0].rms == 0
    assert frames[1].rms == pytest.approx(0.2)


def test_energy_vad_hangover_and_partial_final_frame():
    vad = EnergyVAD(threshold=0.1, frame_size=4, hop_size=4, hangover_frames=1)
    frames = vad.analyze([0.2] * 4 + [0.0] * 4 + [0.0] * 2)
    assert [frame.speech for frame in frames] == [True, True, False]
    assert frames[-1].end_sample == 10


def test_audio_adapter_feeds_multi_domain_fusion():
    vad = EnergyVAD(threshold=0.05, frame_size=4, hangover_frames=0)
    speech = speech_activity_signal("mic-a", vad.analyze([0.2] * 8))
    silence = speech_activity_signal("mic-b", vad.analyze([0.0] * 8))
    fusion = MultiDomainFusion([FeatureSpec("speech_activity", "audio", 0, 1, "higher")])
    ranked = fusion.rank([speech, silence])
    assert ranked[0].candidate_id == "mic-a"


def test_vad_rejects_invalid_samples_and_parameters():
    with pytest.raises(ValueError):
        EnergyVAD(threshold=0)
    with pytest.raises(ValueError):
        EnergyVAD(frame_size=0)
    with pytest.raises(ValueError):
        EnergyVAD(hop_size=0)
    with pytest.raises(ValueError):
        EnergyVAD(hangover_frames=-1)
    with pytest.raises(ValueError):
        EnergyVAD().analyze([0.0, float("nan")])
    with pytest.raises(ValueError):
        EnergyVAD().analyze([1.1])


def test_empty_audio_has_no_frames_and_zero_speech_ratio():
    vad = EnergyVAD(frame_size=8)
    assert vad.analyze([]) == ()
    assert vad.speech_ratio([]) == 0.0
