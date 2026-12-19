"""Train a restricted English command classifier on local Flite-generated speech.
No general ASR, real speakers or microphone recordings are used.
"""
import argparse, io, json, wave
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from vanthex_algorithm.runtime import embodied as e

WORDS={"hello":["hello","hi","hello there","good morning"],
       "identify":["who are you","what is your name","identify yourself","tell me your name"],
       "stop":["stop","please stop","stop now","halt"],
       "unknown":["the sky is blue","open the door","goodbye","what time is it","a small dog","thank you"]}
def data(voices,seed):
    r=np.random.default_rng(seed);xs=[];ys=[]
    for voice in voices:
        for label,phrases in WORDS.items():
            for phrase in phrases:
                with wave.open(io.BytesIO(e.synthesize(phrase,voice)),"rb") as w:
                    a=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768
                variants=[a,np.clip(a*.7+r.normal(0,.002,len(a)),-1,1)] if len(voices)>1 else [a]
                for v in variants:
                    xs.append(e.speech_features(v));ys.append(e.SPEECH_LABELS.index(label))
    for i in range(8):
        xs.append(e.speech_features(r.normal(0,.002,3200)))
        ys.append(e.SPEECH_LABELS.index("unknown"))
    return torch.tensor(np.stack(xs)),torch.tensor(ys)
def main(out):
    torch.set_num_threads(2);torch.manual_seed(56)
    x,y=data(["slt","awb","kal","rms"],10);v,z=data(["kal16"],20)
    p=e.SpeechCommands()
    p.center.copy_(x.mean(0));p.scale.copy_(x.std(0).clamp_min(.05))
    def score():
        with torch.no_grad():
            pred=p(v)
            return {"loss":float(torch.nn.functional.cross_entropy(pred,z)),"correct":int((pred.argmax(1)==z).sum()),"count":len(z)}
    before=score(); opt=torch.optim.AdamW(p.parameters(),lr=.003)
    for _ in range(150):
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(p(x),y);loss.backward();opt.step()
    after=score();save_file(p.state_dict(),out/"speech_commands.safetensors")
    p.load_state_dict(load_file(out/"speech_commands.safetensors"));assert score()==after
    report={"parameters":sum(p.numel() for p in p.parameters()),"updates":150,"training_examples":len(y),"test": "held-out Flite voice kal16, same phrase vocabulary plus noise; no human speech","before":before,"after":after,"labels":e.SPEECH_LABELS}
    (out/"speech_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
