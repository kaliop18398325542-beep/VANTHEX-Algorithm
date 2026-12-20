"""Recovery run from the exact verified VANTHEX v0.9 FP16 checkpoint, not a v0.11 continuation.
Original procedural short-form examples, repository docs; no teacher model.
Holdout is fixed before training; exact free generation is the primary metric.
"""
import argparse, hashlib, json, random, shutil, time
from pathlib import Path
from contextlib import ExitStack
from collections import defaultdict
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from train_base_v09 import corpus as previous_corpus
from vanthex_algorithm.training.profiles import get_model_profile
from vanthex_algorithm.training.model_profile import sequence_parameter_layout
from vanthex_algorithm.training.parameter_layout import validate_safetensors_model_checkpoint
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation
from vanthex_algorithm.training.tokenizer import ByteTokenizer
from vanthex_algorithm.training.safetensors_io import F16ArrayChunks, save_safetensors_sharded_f16
from vanthex_algorithm.runtime.trained_tools import calc
BASE_SHA = "53f870afe6783588feed8cb0a3d8c03826aedd5c0b2c6c15e6982c5bddc0ff60"
def sha(p):
    with Path(p).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def corpus():
    from train_base_v11_gpu import corpus as expanded
    train, previous_hold, old_regression, prose = expanded()
    from vanthex_algorithm.runtime.trained_tools import calc
    hold=[]
    for i,(a,b,op) in enumerate([(91,17,"+"),(83,29,"-"),(92,14,"*"),(98,21,"+"),(97,38,"-")]):
        expr=f"{a}{op}{b}"; answer=calc(expr)
        hold.append(("math",f"Only return the number that equals {expr}.",answer,str(int(answer)+1)))
    for i,xs in enumerate([[44,25,61],[31,62,43,24],[50,28],[32,49,15,66],[47,59,68]]):
        op,answer=[("len",len(xs)),("sum",sum(xs)),("max",max(xs)),("min",min(xs)),("sum",sum(xs))][i]
        hold.append(("code",f"Give the value returned by Python {op}({xs}), as digits only.",str(answer),str(answer+1)))
    for en,zh,wrong in [("flower","花","树"),("computer","电脑","书"),("permission","权限","隐私"),("morning","早晨","夜晚"),("distance","距离","路径")]:
        hold.append(("language",f"Write a Chinese equivalent for the vocabulary item {en!r}.",zh,wrong))
    hold.extend([
        ("tool","A user provides a static photograph for analysis. Name the tool.","image","audio"),
        ("tool","The necessary depth map is not supplied. Name the correct action.","request_input","depth"),
        ("tool","A device microphone has no authorized access. Name the safe action.","request_permission","audio"),
        ("tool","A weighted network route must be computed at minimum cost. Name the tool.","shortest_path","knowledge"),
        ("tool","The request is to calculate the numeric value of a formula. Name the tool.","calculator","video"),
    ])
    held={q for c,q,a,b in hold+previous_hold+old_regression}
    train=[x for x in train if x[1] not in held]
    assert len(hold)==20 and not {q for _,q,_ in train}&held
    # Previously observed v0.11 cases are regression only, not a new holdout.
    prior=[x for c in ("math","code","language","tool") for x in [r for r in previous_hold if r[0]==c][:2]]
    return train,hold,prior,prose
def pack(tok,rows,device):
    pairs=[]
    for category,q,a in rows:
        pre=[] if category=="causal" else tok.encode("Q: "+q+"\nA: ",add_special_tokens=False)
        answer=tok.encode(a,add_special_tokens=False)+[tok.EOS_ID]
        pairs.append(([tok.BOS_ID]+pre+answer[:-1],[-100]*len(pre)+answer))
    width=max(len(x) for x,y in pairs)
    ids=torch.zeros((len(pairs),width),dtype=torch.long)
    labs=torch.full((len(pairs),width),-100,dtype=torch.long)
    for j,(x,y) in enumerate(pairs):
        ids[j,:len(x)]=torch.tensor(x); labs[j,:len(y)]=torch.tensor(y)
    return ids.to(device),labs.to(device)
def norm(s): return s.strip().casefold()
def main(base,out,steps,batch_size,max_seconds,device):
    base,out=Path(base),Path(out)
    if sha(base/"model.safetensors.index.json")!=BASE_SHA: raise ValueError("incorrect v0.9 recovery checkpoint")
    for line in (base/"SHA256SUMS").read_text().splitlines():
        h,name=line.split(maxsplit=1)
        if sha(base/name)!=h: raise ValueError("source checksum mismatch: "+name)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not allocated")
    out.mkdir(parents=True,exist_ok=False)
    dims=get_model_profile("600mb"); validate_safetensors_model_checkpoint(base,dims)
    torch.manual_seed(1209); random.seed(1209)
    if device=="cpu": torch.set_num_threads(6)
    tok=ByteTokenizer(vocabulary_size=dims.vocabulary_size)
    def load(folder):
        w={}
        for rec in json.loads((folder/"model.safetensors.index.json").read_text())["shards"]:
            w.update(load_file(folder/rec["file"],device="cpu"))
        m=build_torch_sequence_foundation(w,dims,trainable=True).to(device)
        assert sum(p.numel() for p in m.parameters())==294819840
        return m
    model=load(base)
    train,hold,regression,prose=corpus()
    def put(name,obj): (out/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    for name,rows in [("train_examples",train),("heldout_examples",hold),("prior_regression",regression),("causal_corpus",prose)]: put(name,rows)
    print("device",torch.cuda.get_device_name(0) if device=="cuda" else "CPU","train",len(train),"holdout",len(hold),"causal",len(prose),flush=True)
    def loss(rows):
        ids,labs=pack(tok,rows,device)
        mask=labs!=-100
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
            hidden=model(ids,return_hidden=True)[mask]
            logits=hidden@model.parameter("output.weight")[:,:259]+model.parameter("output.bias")[:259]
        return torch.nn.functional.cross_entropy(logits.float(),labs[mask]),int(mask.sum())
    @torch.no_grad()
    def evaluate(rows):
        model.eval(); records=[]
        for cat,q,a,b in rows:
            x,n=loss([(cat,q,a)]); y,_=loss([(cat,q,b)])
            records.append(dict(category=cat,question=q,correct=a,incorrect=b,correct_loss=float(x),incorrect_loss=float(y),tokens=n,preferred_correct=bool(x<y)))
        # Batched true greedy decoding, right-padded inputs with per-row last positions.
        for i in range(0,len(rows),8):
            part=rows[i:i+8]
            seqs=[[tok.BOS_ID]+tok.encode("Q: "+q+"\nA: ",add_special_tokens=False) for _,q,_,_ in part]
            generated=[[] for _ in part]; done=[False]*len(part)
            for _ in range(32):
                lens=[len(x) for x in seqs]; ids=torch.zeros((len(part),max(lens)),dtype=torch.long,device=device)
                for j,x in enumerate(seqs): ids[j,:len(x)]=torch.tensor(x,device=device)
                with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
                    h=model(ids,return_hidden=True)[torch.arange(len(part),device=device),torch.tensor(lens,device=device)-1]
                    logits=h@model.parameter("output.weight")[:,:259]+model.parameter("output.bias")[:259]
                preds=(logits[:,2:259].argmax(dim=-1)+2).tolist()
                for j,v in enumerate(preds):
                    if done[j]:continue
                    if v==tok.EOS_ID:done[j]=True
                    else:generated[j].append(v);seqs[j].append(v)
                if all(done):break
            for j,ids in enumerate(generated):
                result=tok.decode(ids)
                records[i+j].update(output=result,exact=norm(result)==norm(part[j][2]),eos=done[j])
        categories=defaultdict(list)
        for r in records: categories[r["category"]].append(r)
        detail={c:dict(count=len(rs),exact=sum(x["exact"] for x in rs),preference=sum(x["preferred_correct"] for x in rs)) for c,rs in categories.items()}
        return dict(count=len(records),exact=sum(r["exact"] for r in records),preference=sum(r["preferred_correct"] for r in records),macro_exact=sum(x["exact"]/x["count"] for x in detail.values())/len(detail),correct_loss=sum(r["correct_loss"]*r["tokens"] for r in records)/sum(r["tokens"] for r in records),categories=detail,records=records)
    before=evaluate(hold); put("before",before)
    print("baseline exact",before["exact"],"/",before["count"],"preference",before["preference"],"CE",before["correct_loss"],flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-5,betas=(.9,.95),weight_decay=0.,fused=device=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=device=="cuda",init_scale=128)
    rng=random.Random(1209); history=[]; start=time.monotonic(); model.train()
    groups=defaultdict(list)
    for row in train: groups[row[0]].append(row)
    cats=["math","language","code","tool"]; updates=0; seen=set()
    for i in range(steps):
        rows=[rng.choice(groups[cats[(i*batch_size+j)%len(cats)]]) for j in range(batch_size)]
        if i%2==0:rows[0]=rng.choice(prose)
        if i%3==0:rows[-1]=rng.choice(train)
        opt.zero_grad(set_to_none=True);v,n=loss(rows); scaler.scale(v).backward(); scaler.unscale_(opt)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        old=scaler.get_scale(); scaler.step(opt);scaler.update(); updated=scaler.get_scale()>=old
        updates+=int(updated); seen.update(q for _,q,_ in rows)
        history.append(dict(attempt=i+1,updated=updated,loss=float(v.detach()),target_tokens=n,grad_norm=float(grad),seconds=time.monotonic()-start))
        if i==0 or (i+1)%5==0: print("step",i+1,"updates",updates,"loss",float(v),"s",round(time.monotonic()-start,1),flush=True)
        if time.monotonic()-start>max_seconds:break
    if updates==0: raise RuntimeError("no optimizer updates")
    del opt,scaler
    def chunks(t):
        f=t.detach().reshape(-1)
        for i in range(0,f.numel(),262144): yield f[i:i+262144].cpu().numpy()
    specs=sequence_parameter_layout(dims)
    manifest=save_safetensors_sharded_f16(out,{s.name:(F16ArrayChunks(chunks(model.parameter(s.name))),s.shape) for s in specs},max_shard_bytes=96000000,metadata={"format":"vanthex-trained-weights-v1","training_status":"v12_recovery_sft","trained":"true","source_index_sha256":BASE_SHA,"optimizer_steps":str(updates)})
    summary=validate_safetensors_model_checkpoint(out,dims)
    old=json.loads((base/"model.safetensors.index.json").read_text()); changed=0
    with ExitStack() as stack:
        prev={r["file"]:stack.enter_context(safe_open(base/r["file"],framework="np")) for r in old["shards"]}
        for rec in manifest["shards"]:
            with safe_open(out/rec["file"],framework="np") as f:
                for key in f.keys():
                    b=f.get_tensor(key);assert np.isfinite(b).all(); changed+=int(np.count_nonzero(prev[old["weight_map"][key]].get_tensor(key)!=b))
    assert changed>0
    tok.save(out/"tokenizer.json")
    cfg=json.loads((base/"vanthex_600mb_causal_model_v1.json").read_text());cfg["status"]="v12_recovery_sft_experiment"
    cfg["training"].update(status=cfg["status"],optimizer_steps=updates,trained_tokens=sum(x["target_tokens"] for x in history if x["updated"]))
    cfg["weights"].update(expected_shards=summary["shard_count"],shard_target_bytes=96000000,file_bytes=sum(p.stat().st_size for p in out.glob("*.safetensors")))
    put("vanthex_600mb_causal_model_v1",cfg); shutil.copy2(base/"persona_config.json",out/"persona_config.json")
    put("update_history",history);shutil.copy2(__file__,out/"train_base_v12_recovery.py")
    model.zero_grad(set_to_none=True);del model
    if device=="cuda":torch.cuda.empty_cache()
    model=load(out); after=evaluate(hold); prior=evaluate(regression)
    report=dict(source_index_sha256=BASE_SHA,new_index_sha256=sha(out/"model.safetensors.index.json"),parameters=294819840,device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,updates=updates,changed_fp16_parameters=changed,target_tokens=cfg["training"]["trained_tokens"],unique_train_questions=len(seen),before=before,after_reloaded=after,prior_regression=prior,primary_target=.8,target_met=after["macro_exact"]>=.8,elapsed_seconds=time.monotonic()-start,limitations="Recovery branch from verified v0.9; earlier v0.11 temporary weights unavailable, no bitwise replay. Narrow 20-case authored benchmark; no real multimedia semantic benchmark, no hardware grants or external tool execution, no outside teacher, no long-run pretraining. Prior router is pinned to previous checkpoint.")
    put("training_report",report)
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS"))
    print("FINAL",json.dumps({k:report[k] for k in ["updates","changed_fp16_parameters","target_tokens","target_met"]}),"exact",after["exact"],"/",after["count"],"categories",after["categories"],"CE",after["correct_loss"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=60);p.add_argument("--batch-size",type=int,default=4);p.add_argument("--max-seconds",type=int,default=240);p.add_argument("--device",choices=["cuda","cpu"],default="cpu")
    a=p.parse_args(); main(a.base,a.out,a.steps,a.batch_size,a.max_seconds,a.device)
