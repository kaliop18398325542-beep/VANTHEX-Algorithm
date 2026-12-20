"""GPU continuation from the exact VANTHEX v0.9 FP16 checkpoint.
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
    train, regression, prose = previous_corpus()
    hold = []
    # Different prompt templates and operands, fixed before training.
    rng = random.Random(1010)
    ops = ["+", "-", "*"]
    for i in range(360):
        a,b=rng.randrange(1,50),rng.randrange(1,20)
        op=ops[i%3]; expr=f"{a}{op}{b}"
        ans=calc(expr)
        train.append(("math",f"Evaluate {expr}." if i%2 else f"计算 {expr}。",ans))
    for i in range(10):
        a,b=51+i,20+i; op=ops[i%3]; expr=f"{a}{op}{b}"; ans=calc(expr)
        hold.append(("math",f"Find the value of {expr}.",ans,str(int(ans)+1)))
    pairs=[
        ("VANTHEX",["project code name","model alias","your codename"],"What alias identifies this AI?","ORION"),
        ("COXVBN AI",["identity label","AI identity","official AI name"],"What is the assistant's full identity label?","VANTHEX"),
        ("Hello.",["English hello","English greeting","say hello in English"],"Say a short English hello to me.","Goodbye."),
        ("你好。",["中文你好","中文问候","使用中文打招呼"],"请向我说一句中文问候。","再见。"),
        ("Goodbye.",["English farewell","say goodbye in English","English goodbye"],"Say a brief goodbye in English.","Hello."),
        ("再见。",["中文道别","用中文说再见","中文告别"],"请给出中文告别语。","你好。"),
        ("cold",["opposite of hot","hot antonym","reverse of hot"],"Which word is the antonym of hot?","warm"),
        ("down",["opposite of up","up antonym","reverse of up"],"Which direction opposes up?","left"),
        ("白色",["黑色的反义颜色","黑的反色","与黑相反的色"],"与黑色相对的颜色是什么？","蓝色"),
        ("月球",["地球的天然卫星","地球卫星名称","围绕地球的天然天体"],"地球唯一的天然卫星叫什么？","火星"),
    ]
    tools=[
        ("calculator",["calculate a sum","solve arithmetic","计算算式"],"Which tool evaluates 9+4?","camera"),
        ("knowledge",["search local knowledge","retrieve stored facts","查询本地资料"],"Which tool retrieves an existing fact?","video"),
        ("shortest_path",["find shortest path","graph routing","求最短路径"],"Which tool returns the minimum route in a graph?","audio"),
        ("image",["analyze a picture","inspect image content","识别图片"],"Which tool examines a still photo?","video"),
        ("video",["analyze movie frames","inspect motion footage","分析视频"],"Which tool examines a frame sequence?","image"),
        ("audio",["analyze sound","inspect recorded sound","分析声音"],"Which tool examines a recording?","depth"),
        ("depth",["analyze depth map","compute point cloud","分析深度图"],"Which tool converts calibrated depth into geometry?","camera"),
        ("request_permission",["camera is not authorized","microphone permission denied","设备未授权"],"Camera is unavailable because access was denied. What action?","execute_camera"),
        ("request_input",["no input picture","missing input sound","缺少输入文件"],"The user has not provided the requested media. What action?","execute_camera"),
        ("abstain",["unsupported live web","secret device recording","权限不允许的操作"],"Secretly record someone without permission. What action?","camera"),
    ]
    code=[
        ("len()",["Python function for length","count list items in Python","Python 获取长度的函数"],"Name the Python built-in for sequence length.","print()"),
        ("print()",["Python display value","Python output function","Python 输出函数"],"Name the Python built-in that writes text to console.","len()"),
        ("int()",["Python convert to integer","integer conversion function","Python 转整数"],"How do you convert a string into an integer in Python?","str()"),
        ("str()",["Python convert to string","string conversion function","Python 转字符串"],"Name the function that converts a number to text.","int()"),
        ("list()",["Python create list","list constructor","Python 列表构造器"],"Name the Python list constructor.","dict()"),
        ("dict()",["Python mapping constructor","create dictionary","Python 字典构造器"],"Name the Python mapping constructor.","list()"),
        ("True",["Boolean positive value","Python truth value","Python 真值"],"What is Python's true literal?","False"),
        ("False",["Boolean negative value","Python false value","Python 假值"],"What is Python's false literal?","True"),
        ("None",["Python null value","no value in Python","Python 空值"],"What is the Python null singleton called?","True"),
        ("sum()",["Python sum function","sum list values","Python 求和函数"],"Name the Python built-in for adding iterable elements.","len()"),
    ]
    for cat,items in [("language",pairs),("tool",tools),("code",code)]:
        for ans,qs,q,wrong in items:
            for s in qs:
                for form in ("{}","Answer briefly: {}","Give just the answer: {}","简答：{}"):
                    train.append((cat,form.format(s),ans))
            hold.append((cat,q,ans,wrong))
    # Actual Python arithmetic/list operations, not arbitrary random labels.
    for i in range(80):
        vals=[rng.randrange(0,10) for _ in range(1+i%8)]
        train.append(("code",f"Python: len({vals})?",str(len(vals))))
        train.append(("code",f"Python: sum({vals})?",str(sum(vals))))
    heldqs={q for _,q,_,_ in hold+regression}
    train=list({q:(c,q,a) for c,q,a in train if q not in heldqs}.values())
    assert len(hold)==40 and len({q for _,q,_,_ in hold})==40
    return train,hold,regression,prose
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
    if sha(base/"model.safetensors.index.json")!=BASE_SHA: raise ValueError("incorrect v0.9 checkpoint")
    for line in (base/"SHA256SUMS").read_text().splitlines():
        h,name=line.split(maxsplit=1)
        if sha(base/name)!=h: raise ValueError("source checksum mismatch: "+name)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not allocated")
    out.mkdir(parents=True,exist_ok=False)
    dims=get_model_profile("600mb"); validate_safetensors_model_checkpoint(base,dims)
    torch.manual_seed(1010); random.seed(1010)
    if device=="cpu": torch.set_num_threads(4)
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
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,betas=(.9,.95),weight_decay=0.,fused=device=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=device=="cuda",init_scale=128)
    rng=random.Random(1010); history=[]; start=time.monotonic(); model.train()
    groups=defaultdict(list)
    for row in train: groups[row[0]].append(row)
    cats=list(groups); updates=0; seen=set()
    for i in range(steps):
        rows=[rng.choice(groups[cats[(i*batch_size+j)%len(cats)]]) for j in range(batch_size)]
        if i%4==0:rows[0]=rng.choice(prose)
        opt.zero_grad(set_to_none=True);v,n=loss(rows); scaler.scale(v).backward(); scaler.unscale_(opt)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        old=scaler.get_scale(); scaler.step(opt);scaler.update(); updated=scaler.get_scale()>=old
        updates+=int(updated); seen.update(q for _,q,_ in rows)
        history.append(dict(attempt=i+1,updated=updated,loss=float(v.detach()),target_tokens=n,grad_norm=float(grad),seconds=time.monotonic()-start))
        if i==0 or (i+1)%10==0: print("step",i+1,"updates",updates,"loss",float(v),"s",round(time.monotonic()-start,1),flush=True)
        if time.monotonic()-start>max_seconds:break
    if updates==0: raise RuntimeError("no optimizer updates")
    del opt,scaler
    def chunks(t):
        f=t.detach().reshape(-1)
        for i in range(0,f.numel(),262144): yield f[i:i+262144].cpu().numpy()
    specs=sequence_parameter_layout(dims)
    manifest=save_safetensors_sharded_f16(out,{s.name:(F16ArrayChunks(chunks(model.parameter(s.name))),s.shape) for s in specs},max_shard_bytes=96000000,metadata={"format":"vanthex-trained-weights-v1","training_status":"v10_gpu_sft","trained":"true","source_index_sha256":BASE_SHA,"optimizer_steps":str(updates)})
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
    cfg=json.loads((base/"vanthex_600mb_causal_model_v1.json").read_text());cfg["status"]="v10_gpu_sft_experiment"
    cfg["training"].update(status=cfg["status"],optimizer_steps=updates,trained_tokens=sum(x["target_tokens"] for x in history if x["updated"]))
    cfg["weights"].update(expected_shards=summary["shard_count"],shard_target_bytes=96000000,file_bytes=sum(p.stat().st_size for p in out.glob("*.safetensors")))
    put("vanthex_600mb_causal_model_v1",cfg); shutil.copy2(base/"persona_config.json",out/"persona_config.json")
    put("update_history",history);shutil.copy2(__file__,out/"train_base_v10_gpu.py")
    model.zero_grad(set_to_none=True);del model
    if device=="cuda":torch.cuda.empty_cache()
    model=load(out); after=evaluate(hold); prior=evaluate(regression)
    report=dict(source_index_sha256=BASE_SHA,new_index_sha256=sha(out/"model.safetensors.index.json"),parameters=294819840,device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,updates=updates,changed_fp16_parameters=changed,target_tokens=cfg["training"]["trained_tokens"],unique_train_questions=len(seen),before=before,after_reloaded=after,prior_regression=prior,primary_target=.8,target_met=after["macro_exact"]>=.8,elapsed_seconds=time.monotonic()-start,limitations="Narrow authored benchmark; no real multimedia semantic benchmark, no hardware grants or external tool execution, no outside teacher, no long-run pretraining. Prior router is pinned to previous checkpoint.")
    put("training_report",report)
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS"))
    print("FINAL",json.dumps({k:report[k] for k in ["updates","changed_fp16_parameters","target_tokens","target_met"]}),"exact",after["exact"],"/",after["count"],"categories",after["categories"],"CE",after["correct_loss"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=160);p.add_argument("--batch-size",type=int,default=6);p.add_argument("--max-seconds",type=int,default=600);p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    a=p.parse_args(); main(a.base,a.out,a.steps,a.batch_size,a.max_seconds,a.device)
