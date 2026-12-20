"""VANTHEX tool policy: native action-token low-rank adaptation, guarded execution.

The host supplies media objects, not model-generated paths or credentials.
Device effects require a host grant AND an exact explicit action request.
"""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from .assistant import Tool, ToolRegistry
from . import trained_tools as t, embodied as e

ACTIONS=("calculator","knowledge","shortest_path","path_then_calculator","image","video","audio","depth","camera","microphone","speaker","abstain")
CODES="ABCDEFGHIJKL"
MEDIA=("image","video","audio","depth")
STATES=("executed","missing_input","invalid_arguments","permission_denied","unavailable","abstained")
FOLLOWUPS=("report_result","request_input","correct_arguments","request_permission","report_unavailable","decline")
GRAM_DIM=512
MAX_BYTES=256
DEVICE_COMMANDS={"camera":("打开摄像头","capture camera"),"microphone":("听一秒声音","listen to microphone"),"speaker":("speak: ",)}
SCHEMAS={
 "calculator":{"expression":"arithmetic expression from request"},
 "knowledge":{"query":"query of local fact inventory"},
 "shortest_path":{"start":"node A-F","goal":"node A-F"},
 "path_then_calculator":{"start":"node A-F","goal":"node A-F","operator":"+ - * /","operand":"number"},
 **{name:{"reference":"host-supplied @id"} for name in MEDIA},
 "camera":{},"microphone":{},"speaker":{"text":"explicit speak: text"},
 "abstain":{}
}

def grams(q):
    q=" ".join(q.lower().split())
    out=torch.zeros(GRAM_DIM)
    for n in (1,2,3):
        for i in range(len(q)-n+1):
            raw=hashlib.blake2b(q[i:i+n].encode(),digest_size=4).digest()
            v=int.from_bytes(raw,"little")
            out[v%GRAM_DIM]+=1 if v>>31 else -1
    return out/out.norm().clamp_min(1)

def binding(q):
    # No implicit file paths, ambiguous handles are not guessed.
    refs=re.findall(r"(?<![\w@])@([A-Za-z0-9_-]{1,32})(?![\w-])",q)
    if len(refs)!=1:raise ValueError("provide exactly one @reference")
    return refs[0]

def schema_inputs(q):
    flags=t.schema_flags(q)
    return torch.tensor(flags+[float(bool(re.search(r"@[A-Za-z0-9_-]+",q)))]+
        [float(q in DEVICE_COMMANDS[n]) for n in ("camera","microphone")]+[float(q.startswith("speak: "))],dtype=torch.float32)

@torch.no_grad()
def encode_features(model,tok,questions,batch_size=4):
    h=[];g=[];s=[]
    for start in range(0,len(questions),batch_size):
        batch=questions[start:start+batch_size]
        ids=[tok.encode("Tool request: "+q+"\nAction:",add_special_tokens=False) for q in batch]
        if any(len(x)>MAX_BYTES for x in ids):raise ValueError("request too long")
        lengths=torch.tensor([len(x) for x in ids])
        padded=torch.zeros((len(ids),int(lengths.max())),dtype=torch.long)
        for i,x in enumerate(ids):padded[i,:len(x)]=torch.tensor(x)
        hidden=model(padded,return_hidden=True)
        # Last hidden token is the native decoder's action prediction position.
        h.append(hidden[torch.arange(len(ids)),lengths-1].float().clone())
        g.extend(grams(q) for q in batch);s.extend(schema_inputs(q) for q in batch)
    return torch.cat(h),torch.stack(g),torch.stack(s)

class ToolPolicy(torch.nn.Module):
    """Rank-8 native output projection update for the 12 action-token columns."""
    def __init__(self,width=1280,rank=8):
        super().__init__()
        self.a=torch.nn.Linear(width,rank,bias=False)
        self.b=torch.nn.Linear(rank,len(ACTIONS),bias=False)
        torch.nn.init.zeros_(self.b.weight)
        self.lexical=torch.nn.Sequential(torch.nn.Linear(GRAM_DIM+8,64),torch.nn.GELU(),torch.nn.Linear(64,len(ACTIONS)))
        self.feedback=torch.nn.Sequential(torch.nn.Linear(len(ACTIONS)+len(STATES),32),torch.nn.GELU(),torch.nn.Linear(32,len(FOLLOWUPS)))
        self.register_buffer("native_weight",torch.zeros(width,len(ACTIONS)))
        self.register_buffer("native_bias",torch.zeros(len(ACTIONS)))
    def forward(self,h,g,s):
        native=(h@self.native_weight+self.native_bias)
        # Constrained action-token logits; the native projection is preserved.
        return native+self.b(self.a(h))+self.lexical(torch.cat((g*5,s*2),-1))
    def advice(self,action,state):
        x=torch.zeros(len(ACTIONS)+len(STATES))
        x[ACTIONS.index(action)]=1;x[len(ACTIONS)+STATES.index(state)]=1
        return self.feedback(x)

def initialize(policy,model,tok):
    ids=[tok.encode(c,add_special_tokens=False)[0] for c in CODES]
    with torch.no_grad():
        policy.native_weight.copy_(model.parameter("output.weight")[:,ids])
        policy.native_bias.copy_(model.parameter("output.bias")[ids])

class Execution:
    def __init__(self,assistant,assets=None):
        self.assistant=assistant
        self.assets=dict(assets or {})
        self.registry=ToolRegistry()
        for name in MEDIA:
            self.registry.register(Tool(name,"Analyze host-supplied "+name,lambda a,n=name:self._media(n,a["reference"])))
        for name in ("camera","microphone","speaker"):
            self.registry.register(Tool(name,"Permission-gated local "+name,lambda a,n=name:self.assistant.registry.call(n,a)))
        for name in ("calculator","knowledge","shortest_path","path_then_calculator"):
            self.registry.register(Tool(name,"Repository algorithm "+name,lambda a,n=name:t.execute(a["query"],n)))
    def _media(self,kind,reference):
        if reference not in self.assets:raise KeyError("reference missing")
        asset=self.assets[reference]
        if asset["kind"]!=kind:raise ValueError("reference modality mismatch")
        kwargs={kind:asset["value"]}
        if kind=="depth":kwargs["calibration"]=asset.get("calibration")
        return self.assistant.observe(**kwargs)[kind]
    def run(self,q,action):
        if action not in ACTIONS:raise ValueError("unknown action")
        result={"tool":action,"arguments":{}}
        if action=="abstain":return {**result,"status":"abstained"}
        try:
            if action in MEDIA:
                try:args={"reference":binding(q)}
                except ValueError:return {**result,"status":"missing_input"}
            elif action in DEVICE_COMMANDS:
                if action=="speaker":
                    if not q.startswith("speak: "):return {**result,"status":"permission_denied"}
                    args={"text":q[7:]}
                    if not args["text"]:return {**result,"status":"invalid_arguments"}
                else:
                    if q not in DEVICE_COMMANDS[action]:return {**result,"status":"permission_denied"}
                    args={}
            else:args={"query":q}
            result["arguments"]=args
            value=self.registry.call(action,args)
            if action in ACTIONS[:4]:
                result["arguments"]=value.get("arguments",args)
                if value["status"]!="executed":return {**result,"status":"invalid_arguments","detail":value.get("reason","invalid")}
                return {**result,"status":"executed","answer":value["answer"],"trace":value.get("trace",[])}
            return {**result,"status":"executed","answer":value}
        except PermissionError:return {**result,"status":"permission_denied"}
        except KeyError:return {**result,"status":"missing_input"}
        except (ValueError,ArithmeticError,SyntaxError):return {**result,"status":"invalid_arguments"}
        except (OSError,RuntimeError,ImportError):return {**result,"status":"unavailable"}

class ToolAssistant:
    def __init__(self,base,embodied_bundle,policy_bundle,devices=None,*,policy_base=None,source_repo=None):
        self.assistant=e.EmbodiedAssistant(base,embodied_bundle,devices)
        root=Path(policy_bundle)
        config=json.loads((root/"config.json").read_text())
        selected=Path(policy_base) if policy_base is not None else Path(base)
        if t.sha(selected/"model.safetensors.index.json")!=config["base_index_sha256"]:raise ValueError("base mismatch")
        if policy_base is None:
            self.policy_model,self.policy_tok=self.assistant.model,self.assistant.tok
        else:
            self.policy_model,self.policy_tok=t.load_base(selected,config["base_index_sha256"])
        self.policy=ToolPolicy()
        self.policy.load_state_dict(load_file(root/"policy.safetensors"))
        self.policy.eval()
        self.source_registry=ToolRegistry()
        if source_repo is not None:
            from .source_index import SourceIndex
            source=SourceIndex(source_repo)
            self.source_registry.register(Tool("source_lookup","Read only repository source",lambda a:source.lookup(a["query"])))
    @torch.inference_mode()
    def reply(self,q,assets=None):
        # Explicit source lookup is a host-authorized read-only tool, separate from learned route labels.
        for prefix in ("source: ","源码: ","源码："):
            if q.startswith(prefix):
                if not self.source_registry.schemas():return {"tool":"source_lookup","status":"unavailable"}
                try:return {"tool":"source_lookup","status":"executed","answer":self.source_registry.call("source_lookup",{"query":q[len(prefix):]})}
                except ValueError:return {"tool":"source_lookup","status":"invalid_arguments"}
        h,g,s=encode_features(self.policy_model,self.policy_tok,[q])
        scores=self.policy(h,g,s)[0]
        action=ACTIONS[int(scores.argmax())]
        # Host exact action check is done in Execution, independent of policy scores.
        result=Execution(self.assistant,assets).run(q,action)
        next_step=FOLLOWUPS[int(self.policy.advice(action,result["status"]).argmax())]
        result["learned_followup"]=next_step
        # Never let learned followup override the real executor status.
        result["required_followup"]=FOLLOWUPS[STATES.index(result["status"])]
        return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description="VANTHEX trained action/feedback policy")
    parser.add_argument("--base",required=True)
    parser.add_argument("--embodied-bundle",required=True)
    parser.add_argument("--policy-bundle",required=True)
    parser.add_argument("--source-repo",help="trusted local checkout for explicit read-only source lookup")
    parser.add_argument("--policy-base",help="optional distinct, hash-bound policy base; original embodied base remains unchanged")
    parser.add_argument("--ask",required=True)
    parser.add_argument("--grant",action="append",choices=["camera","microphone","speaker"],default=[])
    parser.add_argument("--image",nargs=2,metavar=("ID","LOCAL_PATH"))
    parser.add_argument("--video",nargs=2,metavar=("ID","LOCAL_PATH"))
    parser.add_argument("--audio",nargs=2,metavar=("ID","LOCAL_PATH"))
    parser.add_argument("--depth",nargs=2,metavar=("ID","LOCAL_PATH"))
    parser.add_argument("--calibration",help="JSON intrinsics for depth input")
    args=parser.parse_args()
    torch.set_num_threads(4)
    assets={}
    for kind in MEDIA:
        option=getattr(args,kind)
        if option is None:continue
        identity,path=option
        if not Path(path).is_file():parser.error("provide local file paths")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}",identity) or identity in assets:parser.error("invalid or duplicate asset ID")
        if kind=="image":
            from PIL import Image
            with Image.open(path) as im:
                im.thumbnail((512,512));value=np.array(im.convert("RGB"))
        elif kind=="audio":value=e.read_wav(path)
        elif kind=="depth":value=np.load(path,allow_pickle=False)
        else:
            import cv2
            cap=cv2.VideoCapture(path);value=[]
            try:
                for _ in range(32):
                    ok,frame=cap.read()
                    if not ok:break
                    value.append(cv2.cvtColor(cv2.resize(frame,(160,160)),cv2.COLOR_BGR2RGB))
            finally:cap.release()
        assets[identity]={"kind":kind,"value":value}
        if kind=="depth":assets[identity]["calibration"]=json.loads(args.calibration or "{}")
    assistant=ToolAssistant(args.base,args.embodied_bundle,args.policy_bundle,e.Devices(args.grant),policy_base=args.policy_base,source_repo=args.source_repo)
    print(json.dumps(assistant.reply(args.ask,assets),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
