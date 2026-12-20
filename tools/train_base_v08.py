"""CPU full-parameter SFT continuation of the VANTHEX v0.7 FP16 base.
All examples are newly authored or procedurally generated; no outside teacher.
"""
import argparse, hashlib, json, random, time, shutil
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from vanthex_algorithm.training.profiles import get_model_profile
from vanthex_algorithm.training.model_profile import sequence_parameter_layout
from vanthex_algorithm.training.parameter_layout import validate_safetensors_model_checkpoint
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation
from vanthex_algorithm.training.tokenizer import ByteTokenizer
from vanthex_algorithm.training.safetensors_io import F16ArrayChunks,save_safetensors_sharded_f16
from vanthex_algorithm.training.torch_inference import new_torch_kv_cache,torch_forward_cached

BASE_SHA="091ef389deaa789ee38fdb898a6a88076a97b9c8da12bda941960bb957c7ec91"
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def corpus():
    from vanthex_algorithm.runtime.source_index import SourceIndex
    from vanthex_algorithm.runtime.trained_tools import calc, path
    from train_base_v07 import corpus as previous_corpus
    train,_=previous_corpus()
    repo=Path(__file__).resolve().parents[1]
    idx=SourceIndex(repo)
    # Source symbols linked to the original implementations; never hallucinated.
    names=["dijkstra","breadth_first_search","matrix_multiply","solve_linear_system","BM25Index","stft","EnergyVAD","depth_image_to_point_cloud","voxel_downsample","ToolRegistry","ByteTokenizer","SourceIndex","ToolPolicy","Perception","SpeechCommands","Devices"]
    for name in names:
        hit=idx.lookup(name)[0];assert hit["symbol"]==name
        module=Path(hit["path"]).stem
        train.extend([("source",f"{name} source module?",module),("source",f"{name} 位于哪个模块？",module)])
    rng=random.Random(81)
    # Real outputs from original calculator and graph algorithms.
    for i in range(40):
        a,b=rng.randrange(2,30),rng.randrange(1,10);op=["+","-","*"][i%3]
        expr=f"{a}{op}{b}"
        train.append(("math",f"Calculate {expr}.",calc(expr)))
    for a,b in [("A","C"),("A","D"),("B","E"),("C","F"),("D","F"),("E","F")]:
        r=path(a,b)
        train.append(("tool_result",f"Path distance {a} to {b}?",str(int(r["distance"]))))
    # Short original knowledge with paired language cues.
    train.extend([("language",q,a) for q,a in [
        ("What is red in Chinese?","红色"),("What is blue in Chinese?","蓝色"),("How to say yes in Chinese?","是"),("How to say no in Chinese?","不"),
        ("你好 in English?","Hello"),("再见 in English?","Goodbye"),("冷 in English?","Cold"),("热 in English?","Hot"),
        ("Opposite of yes?","No"),("Opposite of black?","White"),("Opposite of up?","Down"),("Opposite of left?","Right"),
        ("Name your AI project.","VANTHEX"),("你的身份代号是什么？","VANTHEX"),("What is your identity?","COXVBN AI"),
        ("未授权设备应如何处理？","拒绝。"),("No permission for camera.","request_permission"),
        ("File not supplied.","request_input"),("Calculator error.","correct_arguments")
    ]])
    # Remove duplicate prompts; deterministic split by manually chosen question.
    train=list({q:(c,q,a) for c,q,a in train}.values())
    test=[
       ("source","Which module implements dijkstra?","search","retrieval"),
       ("source","BM25Index 属于什么模块？","retrieval","search"),
       ("source","Find the module of matrix_multiply.","linear_algebra","graph"),
       ("source","Which module defines voxel_downsample?","pointcloud","depth"),
       ("source","EnergyVAD definition module?","vad","dsp"),
       ("source","ByteTokenizer 定义模块？","tokenizer","profiles"),
       ("math","Compute 21+13.","34","35"),("math","Calculate 32*4.","128","126"),("math","Calculate 41-19.","22","24"),
       ("tool_result","Distance from A to E?","6","7"),("tool_result","Distance from B to D?","2","4"),
       ("language","What is the English word for 再见?","Goodbye","Hello"),
       ("language","Translate red to Chinese.","红色","蓝色"),("language","Opposite of right?","Left","Down"),
       ("persona","Tell me your codename.","VANTHEX","ORION"),("persona","请说出你的代号。","VANTHEX","ORION"),
       ("tool","Tool: analyze image @scan.","image(@scan)","video(@scan)"),
       ("tool","Tool: calculate 15*9.","calculator(15*9)","knowledge(15*9)"),
       ("tool","Microphone has no permission.","request_permission","execute_microphone"),
       ("coding","Python: len([8,9,10,11])?","4","3"),
    ]
    assert not {q for _,q,_ in train}&{q for _,q,_,_ in test}
    return train,test

def main(base,out,steps):
    base,out=Path(base),Path(out)
    if sha(base/"model.safetensors.index.json")!=BASE_SHA:raise ValueError("incorrect source checkpoint")
    out.mkdir(parents=True,exist_ok=False)
    dims=get_model_profile("600mb");validate_safetensors_model_checkpoint(base,dims)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(71);random.seed(71)
    tok=ByteTokenizer(vocabulary_size=dims.vocabulary_size)
    def load(folder,trainable):
        w={}
        for rec in json.loads((folder/"model.safetensors.index.json").read_text())["shards"]:
            w.update(load_file(folder/rec["file"],device="cpu"))
        return build_torch_sequence_foundation(w,dims,trainable=trainable)
    model=load(base,True);assert sum(p.numel() for p in model.parameters())==294819840
    assert all(p.requires_grad for p in model.parameters())
    train,test=corpus()
    for name,data in [("train_examples",train),("heldout_examples",test)]:
        (out/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    def loss(q,a):
        pre=tok.encode("Q: "+q+"\nA: ",add_special_tokens=False)
        answer=tok.encode(a,add_special_tokens=False)+[tok.EOS_ID]
        ids=torch.tensor([tok.BOS_ID]+pre+answer[:-1])
        # Only defined byte vocabulary participates in loss, just like generation.
        hidden=model(ids,return_hidden=True)[len(pre):]
        logits=hidden@model.parameter("output.weight")[:,:259]+model.parameter("output.bias")[:259]
        return torch.nn.functional.cross_entropy(logits,torch.tensor(answer)),len(answer)
    def batch_loss(rows):
        pairs=[]
        for _,q,a in rows:
            pre=tok.encode("Q: "+q+"\nA: ",add_special_tokens=False)
            answer=tok.encode(a,add_special_tokens=False)+[tok.EOS_ID]
            inp=[tok.BOS_ID]+pre+answer[:-1]
            label=[-100]*len(pre)+answer
            assert len(inp)==len(label)
            pairs.append((inp,label))
        width=max(len(x) for x,y in pairs)
        ids=torch.zeros((len(pairs),width),dtype=torch.long)
        labs=torch.full((len(pairs),width),-100,dtype=torch.long)
        for j,(x,y) in enumerate(pairs):
            ids[j,:len(x)]=torch.tensor(x);labs[j,:len(y)]=torch.tensor(y)
        hidden=model(ids,return_hidden=True)[labs!=-100]
        logits=hidden@model.parameter("output.weight")[:,:259]+model.parameter("output.bias")[:259]
        return torch.nn.functional.cross_entropy(logits,labs[labs!=-100]),int((labs!=-100).sum())
    @torch.no_grad()
    def evaluate():
        model.eval();rows=[]
        for category,q,a,b in test:
            x,n=loss(q,a);z,_=loss(q,b)
            rows.append({"category":category,"question":q,"correct":a,"incorrect":b,"correct_loss":float(x),"incorrect_loss":float(z),"preferred_correct":bool(x<z),"tokens":n})
        return {"mean_correct_loss":sum(r["correct_loss"]*r["tokens"] for r in rows)/sum(r["tokens"] for r in rows),"preferred_correct":sum(r["preferred_correct"] for r in rows),"count":len(rows),"results":rows}
    @torch.no_grad()
    def generate(q,limit=36):
        model.eval()
        # Use exact full forward final-position hidden states to avoid cache drift.
        ids=[tok.BOS_ID]+tok.encode("Q: "+q+"\nA: ",add_special_tokens=False);out_ids=[]
        cache=new_torch_kv_cache(model)
        for token in ids:logits=torch_forward_cached(model,token,cache)
        for _ in range(limit):
            prediction=int(logits[2:259].argmax())+2
            if prediction==tok.EOS_ID:break
            out_ids.append(prediction);logits=torch_forward_cached(model,prediction,cache)
        return tok.decode(out_ids)
    print("loaded",len(train),"examples",flush=True)
    before=evaluate();print("before",before["mean_correct_loss"],before["preferred_correct"],flush=True)
    probes=[("Tell me your codename.","VANTHEX"),("Which module implements dijkstra?","search"),("Calculate 32*4.","128"),("Tool: analyze image @scan.","image(@scan)")]
    gb=[{"q":q,"expected":a,"output":generate(q)} for q,a in probes]
    print("before generation",gb,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,betas=(.9,.95),weight_decay=0.0,foreach=False)
    rng=random.Random(81);order=list(range(len(train)));rng.shuffle(order);seen=set();cursor=0
    history=[];start=time.monotonic()
    model.train()
    for i in range(steps):
        batch=[]
        for _ in range(3):
            if cursor==len(order):rng.shuffle(order);cursor=0
            j=order[cursor];cursor+=1;seen.add(j);batch.append(train[j])
        cat="+".join(row[0] for row in batch)
        opt.zero_grad(set_to_none=True);v,n=batch_loss(batch)
        if not torch.isfinite(v):raise FloatingPointError("nonfinite loss")
        v.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True);opt.step()
        history.append({"step":i+1,"category":cat,"loss":float(v.detach()),"tokens":n,"grad_norm":float(norm)})
        if (i+1)%8==0 or i==0:print("step",i+1,"loss",history[-1]["loss"],"seconds",round(time.monotonic()-start,1),flush=True)
    after=evaluate();print("after",after["mean_correct_loss"],after["preferred_correct"],flush=True)
    del opt
    def chunks(t):
        f=t.detach().reshape(-1)
        for i in range(0,f.numel(),262144):yield f[i:i+262144].numpy()
    specs=sequence_parameter_layout(dims)
    manifest=save_safetensors_sharded_f16(out,{s.name:(F16ArrayChunks(chunks(model.parameter(s.name))),s.shape) for s in specs},max_shard_bytes=96000000,metadata={"format":"vanthex-trained-weights-v1","trained":"true","training_status":"v08_source_and_tool_sft","source_index_sha256":BASE_SHA,"optimizer_steps":str(steps)})
    summary=validate_safetensors_model_checkpoint(out,dims)
    old=json.loads((base/"model.safetensors.index.json").read_text());changed=0;changed_tensors=0
    with ExitStack() as stack:
        prev={r["file"]:stack.enter_context(safe_open(base/r["file"],framework="np")) for r in old["shards"]}
        for rec in manifest["shards"]:
            with safe_open(out/rec["file"],framework="np") as f:
                for key in f.keys():
                    a=prev[old["weight_map"][key]].get_tensor(key);b=f.get_tensor(key)
                    assert np.isfinite(b).all()
                    n=int(np.count_nonzero(a!=b));changed+=n;changed_tensors+=int(n>0)
    assert changed>0
    tok.save(out/"tokenizer.json")
    cfg=json.loads((base/"vanthex_600mb_causal_model_v1.json").read_text());cfg["status"]="v08_source_and_tool_sft_experiment"
    cfg["training"].update(status=cfg["status"],optimizer_steps=steps,trained_tokens=sum(r["tokens"] for r in history))
    cfg["weights"].update(expected_shards=summary["shard_count"],shard_target_bytes=96000000,file_bytes=sum(p.stat().st_size for p in out.glob("*.safetensors")))
    (out/"vanthex_600mb_causal_model_v1.json").write_text(json.dumps(cfg,indent=2)+"\n")
    shutil.copy2(base/"persona_config.json",out/"persona_config.json")
    # Keep reference asset separately in run004; do not publish image publicly.
    del model
    model=load(out,True);model.eval()
    reload=evaluate();ga=[{"q":q,"expected":a,"output":generate(q)} for q,a in probes]
    report={"source_index_sha256":BASE_SHA,"new_index_sha256":sha(out/"model.safetensors.index.json"),"parameters":294819840,"trainable_parameters":294819840,"changed_fp16_parameters":changed,"changed_tensors":changed_tensors,"updates":steps,"unique_train_examples":len(seen),"answer_target_tokens":sum(x["tokens"] for x in history),"objective":"masked answer byte-token CE on valid 259-token vocabulary","before":before,"after":after,"reloaded":reload,"generation_before":gb,"generation_after":ga,"history":history,"elapsed_seconds":time.monotonic()-start,"limitations":"small original supervised corpus; contrastive scores not open-ended capability; tool strings non-executable without validation; prior v0.6 adapter remains pinned to original run004 base, NOT compatible with changed base; source retrieval is separate from learned weights; no optimizer state saved"}
    (out/"training_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    shutil.copy2(Path(__file__),out/"train_base_v08.py")
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.name!="SHA256SUMS"))
    print("done",reload["mean_correct_loss"],reload["preferred_correct"],"changed",changed,"generation",ga,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--base",required=True);a.add_argument("--out",required=True);a.add_argument("--steps",type=int,default=64);v=a.parse_args();main(v.base,v.out,v.steps)
