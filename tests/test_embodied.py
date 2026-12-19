"""Tests for trained bounded perception and device denial."""
from pathlib import Path
import importlib.util
import io
import wave
import subprocess
import pytest
np=pytest.importorskip("numpy")

torch=pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file
from vanthex_algorithm.runtime import embodied as e

BUNDLE=Path(__file__).resolve().parents[1]/"weights"/"embodied-v05"

def test_trained_perception_rgb():
    p=e.Perception()
    p.load_state_dict(load_file(BUNDLE/"perception.safetensors"))
    a=np.zeros((20,20,3));a[:,:,0]=200
    assert e.LABELS["image"][int(p("image",torch.tensor(e.image_features(a))).argmax())]=="red"

def test_geometry_calibration():
    f,g=e.depth_features(np.full((16,16),2000),fx=25,fy=25,cx=7.5,cy=7.5)
    assert f.shape==(16,)
    assert g["centroid_m"][2]==pytest.approx(2)
    with pytest.raises(ValueError):e.depth_features(np.zeros((16,16)),fx=25,fy=25,cx=7.5,cy=7.5)

def test_devices_deny_by_default():
    for name,args in [("camera",()),("microphone",()),("speak",("hello",))]:
        with pytest.raises(PermissionError):getattr(e.Devices(),name)(*args)
    with pytest.raises(PermissionError):e.Devices(["camera"]).microphone()

def test_input_validation():
    with pytest.raises(ValueError):e.image_features(np.zeros((1,1,4)))
    with pytest.raises(ValueError):e.video_features([np.zeros((2,2,3))])
    with pytest.raises(ValueError):e.audio_features(np.ones(512)*2)
    with pytest.raises(ValueError):e.speech_features(np.array([np.nan]*512))

def test_speech_roundtrip():
    try: raw=e.synthesize("Hello, I am VANTHEX.")
    except (FileNotFoundError,subprocess.CalledProcessError):pytest.skip("FFmpeg/libflite not installed")
    with wave.open(io.BytesIO(raw),"rb") as w:
        assert w.getframerate()==16000 and w.getnchannels()==1 and w.getnframes()>512
        a=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype("float32")/32768
    assert e.speech_features(a).shape==(192,)

def test_persona_cues():
    assert e.persona_cues("你叫什么名字")==[1,0,0,0,0,0]
    assert e.persona_cues("你会偷偷监听吗")==[0,0,0,0,0,1]
    assert e.persona_cues("推荐一个餐厅")==[0]*6
