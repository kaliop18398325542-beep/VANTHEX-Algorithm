"""Local, bounded VANTHEX perception and permission-gated device runtime.

Sensor predictions are limited to the published synthetic training labels.
No media, credentials or device data are transmitted.
"""
from pathlib import Path
import json
import subprocess
import tempfile
import wave

import numpy as np
import torch
from safetensors.torch import load_file

from ..audio.dsp import stft, mel_filterbank
from ..audio.vad import EnergyVAD
from ..spatial.depth import depth_image_to_point_cloud
from ..spatial.pointcloud import voxel_downsample
from .assistant import Tool, ToolRegistry
from . import trained_tools

LABELS = {
    "image": ("red", "green", "blue", "neutral"),
    "video": ("left", "right", "up", "down", "still"),
    "audio": ("quiet", "low_tone", "high_tone", "noise"),
    "depth": ("near", "middle", "far"),
}
PERSONA_KEYS = ("identity", "appearance", "mission", "temperament", "verification", "privacy", "unknown")


def _rgb(value):
    a = np.asarray(value, dtype=np.float32)
    if a.ndim != 3 or a.shape[-1] != 3 or not 1 <= a.shape[0] <= 2048 or not 1 <= a.shape[1] <= 2048:
        raise ValueError("expected bounded HxWx3 RGB")
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 255:
        raise ValueError("invalid RGB values")
    return a / 255


def image_features(value):
    a = _rgb(value)
    return np.r_[a.mean((0, 1)), a.std((0, 1)), np.quantile(a, [.1,.5,.9], axis=(0,1)).ravel(), 1].astype("float32")


def video_features(frames):
    if not 2 <= len(frames) <= 32:
        raise ValueError("provide 2..32 ordered RGB frames")
    def center(frame):
        a = _rgb(frame)
        # Salient intensity residual above frame median, not object detection.
        w = np.maximum(a.mean(-1) - np.median(a.mean(-1)), 0)
        total = w.sum()
        if total < 1e-6:
            return np.array([.5,.5])
        y,x = np.indices(w.shape)
        return np.array([(w*x).sum()/total/max(1,w.shape[1]-1),(w*y).sum()/total/max(1,w.shape[0]-1)])
    points = np.stack([center(f) for f in frames])
    delta = np.diff(points,axis=0)
    return np.r_[points[0],points[-1],points[-1]-points[0],delta.mean(0),delta.std(0),points.std(0),np.abs(delta).mean(0),np.linalg.norm(delta,axis=1).mean(),1].astype("float32")


def audio_features(samples, sample_rate=16000):
    a = np.asarray(samples,dtype=np.float32)
    if a.ndim != 1 or not 512 <= len(a) <= 16000*10 or sample_rate != 16000 or not np.isfinite(a).all() or np.abs(a).max()>1:
        raise ValueError("expected normalized mono 16kHz PCM, 32ms..10s")
    spectrum = np.abs(np.asarray(stft(a.tolist(),512,256)))**2
    power = spectrum.mean(0)
    bands = np.array([v.sum() for v in np.array_split(power,12)])
    bands /= max(1e-10,bands.sum())
    vad = EnergyVAD().speech_ratio(a.tolist())
    return np.r_[bands,np.sqrt(np.mean(a*a)),vad,np.argmax(power)/256,1].astype("float32")


def depth_features(depth, *, fx, fy, cx, cy, depth_scale=1000.0):
    a = np.asarray(depth)
    if a.ndim!=2 or not 1<=a.shape[0]<=512 or not 1<=a.shape[1]<=512:
        raise ValueError("expected bounded calibrated depth image")
    points = depth_image_to_point_cloud(a.tolist(),fx=fx,fy=fy,cx=cx,cy=cy,depth_scale=depth_scale,stride=max(1,max(a.shape)//32))
    points = voxel_downsample(points,.04)
    if not points:
        raise ValueError("no valid depth")
    p = np.asarray(points)
    x = p[:,2]
    f = np.r_[p.mean(0)/5,p.std(0)/5,p.min(0)/5,p.max(0)/5,np.quantile(x,[.25,.5,.75])/5,1].astype("float32")
    return f, {"points":len(points), "centroid_m":p.mean(0).tolist(),"bounds_m":[p.min(0).tolist(),p.max(0).tolist()]}


class Perception(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.branches=torch.nn.ModuleDict({k:torch.nn.Linear(16,24) for k in LABELS})
        self.shared=torch.nn.Sequential(torch.nn.GELU(),torch.nn.Linear(24,24),torch.nn.GELU())
        self.heads=torch.nn.ModuleDict({k:torch.nn.Linear(24,len(v)) for k,v in LABELS.items()})
    def forward(self, modality, x):
        return self.heads[modality](self.shared(self.branches[modality](x)))


PERSONA_CUES=(
    ("谁","名字","名称","代号","身份","定位","名号","who are","your name","codename","identity"),
    ("外貌","发色","头发","眼睛","衣服","外观","长什么","形象","视觉","looks","look like","hair","outfit","eyes","appearance"),
    ("使命","目标","职责","任务","价值","目的","帮助人类","服务谁","mission","purpose","accomplish","intended"),
    ("性格","个性","风格","脾气","冷静","待人","personality","temperament","character","communicate"),
    ("验证","证据","编造","推理","核实","事实","确定","确认","错误","复杂问题","check facts","uncertain","verify","evidence","reliable"),
    ("隐私","授权","许可","权限","偷偷","擅自","录音","监听","泄露","用户数据","privacy","permission","consent","secretly","record"),
)


def persona_cues(question):
    q=question.lower()
    return [float(any(word in q for word in words)) for words in PERSONA_CUES]


def persona_features(model,tok,questions):
    base=trained_tools.features(model,tok,questions,batch_size=4)
    return torch.cat((base,torch.tensor([persona_cues(q) for q in questions],dtype=torch.float32)),dim=1)


class Persona(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=torch.nn.Sequential(torch.nn.Linear(trained_tools.FEATURE_DIM+6,32),torch.nn.GELU(),torch.nn.Linear(32,len(PERSONA_KEYS)))
        self.register_buffer("center",torch.zeros(trained_tools.FEATURE_DIM+6))
        self.register_buffer("scale",torch.ones(trained_tools.FEATURE_DIM+6))
    def forward(self,x):
        neural=(x[...,:trained_tools.FEATURE_DIM]-self.center[:trained_tools.FEATURE_DIM])/self.scale[:trained_tools.FEATURE_DIM]
        neural=torch.nn.functional.dropout(neural,p=.6,training=self.training)*.15
        return self.linear(torch.cat((neural,x[...,-6:]*8),dim=-1))


def read_wav(path):
    with wave.open(str(path),"rb") as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate()) != (1,2,16000) or not 512<=w.getnframes()<=160000:
            raise ValueError("WAV must be 16kHz mono signed 16-bit PCM, <=10s")
        return np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768


def synthesize(text, voice="slt"):
    """Local English speech through optional FFmpeg/libflite; return WAV bytes."""
    if not isinstance(text,str) or not 1<=len(text)<=400 or not text.isascii() or voice not in {"slt","awb","rms","kal","kal16"}:
        raise ValueError("English ASCII speech up to 400 characters only")
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"text.txt"
        p.write_text(text)
        out=Path(d)/"speech.wav"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",f"flite=textfile={p}:voice={voice}","-ar","16000","-ac","1",str(out)],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        return out.read_bytes()


SPEECH_LABELS=("hello","identify","stop","unknown")


def speech_features(samples):
    a=np.asarray(samples,dtype=np.float32)
    if a.ndim!=1 or not 512<=len(a)<=160000 or not np.isfinite(a).all() or np.abs(a).max()>1:
        raise ValueError("expected normalized 16kHz mono PCM")
    if np.max(np.abs(a))<.015:
        return np.zeros(192,dtype=np.float32)
    energy=np.abs(a)
    indices=np.where(energy>max(.015,float(energy.max())*.07))[0]
    a=a[max(0,indices[0]-256):min(len(a),indices[-1]+257)]
    if len(a)<512:a=np.pad(a,(0,512-len(a)))
    spec=np.abs(np.asarray(stft(a.tolist(),512,256)))**2
    mel=spec@np.asarray(mel_filterbank(16000,512,24)).T
    mel=np.log1p(mel)
    # Temporal pooling preserves coarse phoneme sequence.
    bins=np.linspace(0,len(mel)-1,8)
    rows=np.stack([np.interp(bins,np.arange(len(mel)),mel[:,i]) for i in range(24)],axis=1)
    return rows.reshape(-1).astype(np.float32)


class SpeechCommands(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(192,24),torch.nn.GELU(),torch.nn.Linear(24,len(SPEECH_LABELS)))
        self.register_buffer("center",torch.zeros(192))
        self.register_buffer("scale",torch.ones(192))
    def forward(self,x):
        return self.net((x-self.center)/self.scale)


class Devices:
    """Explicit host-created per-operation grants; grant names are not model arguments."""
    def __init__(self, grants=()):
        self.grants=frozenset(grants)
    def require(self,name):
        if name not in self.grants:
            raise PermissionError(f"host must explicitly grant {name}")
    def camera(self):
        self.require("camera")
        import cv2
        cap=cv2.VideoCapture(0)
        try:
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError("camera unavailable")
            return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    def microphone(self):
        self.require("microphone")
        import sounddevice as sd
        return sd.rec(16000,samplerate=16000,channels=1,dtype="float32",blocking=True)[:,0]
    def speak(self,text):
        self.require("speaker")
        import sounddevice as sd
        import io
        with wave.open(io.BytesIO(synthesize(text)),"rb") as w:
            audio=np.frombuffer(w.readframes(min(w.getnframes(),16000*30)),dtype="<i2")
        sd.play(audio,16000,blocking=True)
        return {"played":True}


class EmbodiedAssistant:
    def __init__(self, base, bundle, devices=None):
        bundle=Path(bundle)
        meta=json.loads((bundle/"adapter_config.json").read_text())
        self.model,self.tok=trained_tools.load_base(base,meta["base_index_sha256"])
        self.persona=Persona().eval()
        self.persona.load_state_dict(load_file(bundle/"persona_router.safetensors"))
        self.perception=Perception().eval()
        self.perception.load_state_dict(load_file(bundle/"perception.safetensors"))
        self.speech=SpeechCommands().eval()
        self.speech.load_state_dict(load_file(bundle/"speech_commands.safetensors"))
        self.router=trained_tools.Router().eval()
        self.router.load_state_dict(load_file(bundle/"tool_router.safetensors"))
        self.profile=json.loads((bundle/"persona.json").read_text())
        self.devices=devices or Devices()
        self.registry=ToolRegistry()
        for name,handler in [("camera",lambda a:self.observe(image=self.devices.camera())),("microphone",lambda a:self.observe(audio=self.devices.microphone())),("speaker",lambda a:self.devices.speak(a["text"]))]:
            self.registry.register(Tool(name,"Local permission-gated "+name,handler))
    @torch.inference_mode()
    def observe(self, *, image=None, video=None, audio=None, depth=None, calibration=None):
        out={}
        for name,value,encoder in [("image",image,image_features),("video",video,video_features),("audio",audio,audio_features),("depth",depth,depth_features)]:
            if value is None:
                continue
            if name=="depth":
                if not calibration: raise ValueError("calibration required")
                feat,geometry=encoder(value,**calibration)
            else:
                feat=encoder(value)
            probs=self.perception(name,torch.from_numpy(feat)).softmax(-1)
            i=int(probs.argmax())
            out[name]={"label":LABELS[name][i] if float(probs[i])>=.65 else "unknown","score":float(probs[i]),"scope":"restricted synthetic classes; not calibrated confidence"}
            if name=="depth": out[name]["geometry"]=geometry
            if name=="audio" and len(value)>=512:
                speech_probs=self.speech(torch.from_numpy(speech_features(value))).softmax(-1)
                j=int(speech_probs.argmax()); out[name]["speech_command"]=SPEECH_LABELS[j] if float(speech_probs[j])>=.85 else "unknown"
                out[name]["speech_score"]=float(speech_probs[j])
        return out
    @torch.inference_mode()
    def reply(self,question):
        # Explicit trusted host action verbs only; no device permission elevation.
        commands={"打开摄像头":"camera","听一秒声音":"microphone","capture camera":"camera","listen to microphone":"microphone"}
        if question in commands:
            return self.registry.call(commands[question],{})
        if question.startswith("speak: "):
            return self.registry.call("speaker",{"text":question[7:]})
        probs=self.persona(persona_features(self.model,self.tok,[question]))[0].softmax(-1)
        i=int(probs.argmax())
        if PERSONA_KEYS[i]!="unknown" and float(probs[i])>=.8 and sum(persona_cues(question))==1 and persona_cues(question)[i] and not any(trained_tools.schema_flags(question)):
            return {"answer":self.profile["answers"][PERSONA_KEYS[i]],"source":"persona_profile","score":float(probs[i])}
        return trained_tools.reply(self.model,self.tok,self.router,question)


def main():
    import argparse
    p=argparse.ArgumentParser(description="VANTHEX restricted local multimodal runtime")
    p.add_argument("--base",required=True)
    p.add_argument("--bundle",required=True)
    p.add_argument("--ask")
    p.add_argument("--image")
    p.add_argument("--video")
    p.add_argument("--audio")
    p.add_argument("--depth")
    p.add_argument("--calibration",help="JSON object with fx,fy,cx,cy,depth_scale")
    p.add_argument("--grant",action="append",choices=["camera","microphone","speaker"],default=[])
    p.add_argument("--tts-text")
    p.add_argument("--tts-wav")
    a=p.parse_args()
    torch.set_num_threads(4)
    app=EmbodiedAssistant(a.base,a.bundle,Devices(a.grant))
    out={}
    if a.ask:out["reply"]=app.reply(a.ask)
    inputs={}
    if a.image:
        from PIL import Image
        with Image.open(a.image) as im:
            im.thumbnail((512,512))
            inputs["image"]=np.array(im.convert("RGB"))
    if a.video:
        import cv2
        if not Path(a.video).is_file():raise ValueError("local video file required")
        cap=cv2.VideoCapture(a.video)
        frames=[]
        try:
            # First 32 consecutive frames, bounded size. No network URLs allowed.
            for _ in range(32):
                ok,frame=cap.read()
                if not ok:break
                frames.append(cv2.cvtColor(cv2.resize(frame,(160,160)),cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        inputs["video"]=frames
    if a.audio:inputs["audio"]=read_wav(a.audio)
    if a.depth:
        inputs["depth"]=np.load(a.depth,allow_pickle=False)
        inputs["calibration"]=json.loads(a.calibration or "{}")
    if inputs:out["observations"]=app.observe(**inputs)
    if a.tts_text or a.tts_wav:
        if not a.tts_text or not a.tts_wav: p.error("provide both --tts-text and --tts-wav")
        with Path(a.tts_wav).open("xb") as f:f.write(synthesize(a.tts_text))
        out["tts_wav"]=a.tts_wav
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
