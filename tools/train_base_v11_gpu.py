"""GPU continuation from the exact VANTHEX v0.10 FP16 checkpoint.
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
BASE_SHA = "b65f80fcfc8939ef815f807b72496d5973304d2ac4336871290c896b56c8c9bb"
def sha(p):
    with Path(p).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def corpus():
    from train_base_v10_gpu import corpus as previous
    from vanthex_algorithm.runtime.trained_tools import calc, path
    train, old_hold, old_regression, prose = previous()
    rng=random.Random(1127)
    hold=[]
    # Independent test prompts and numerical expression families set before fitting.
    for i in range(20):
        a,b=71+i,33+i%11
        op=("+","-","*")[i%3]
        expr=f"{a}{op}{b}"; ans=calc(expr)
        hold.append(("math",f"Give the numerical result of {expr}, without explanation.",ans,str(int(ans)+1)))
    for a in range(1,71):
        for b in range(1,33):
            for op in ("+","-","*"):
                e=f"{a}{op}{b}"; ans=calc(e)
                templ=rng.choice(["Compute {}.","What is {}?","Find {}.","计算 {}。","请给出 {} 的结果。"])
                train.append(("math",templ.format(e),ans))
    for i in range(2000):
        a,b,c=[rng.randint(1,30) for _ in range(3)]
        e=f"({a}+{b})*{c}" if i%2 else f"{a}*{b}-{c}"
        train.append(("math",rng.choice(["Evaluate {}.","Calculate {}.","计算 {}。"]).format(e),calc(e)))
    # Actual code semantics, not random answers.
    for i in range(3000):
        xs=[rng.randint(0,20) for _ in range(rng.randint(1,9))]
        op,ans=rng.choice([("len",len(xs)),("sum",sum(xs)),("max",max(xs)),("min",min(xs))])
        train.append(("code",rng.choice(["What does Python {} return?","Python: {}?","Python 表达式 {} 的结果是什么？"]).format(f"{op}({xs})"),str(ans)))
    for i in range(20):
        xs=[21+i,30+i,42+i,51+i][:2+i%3]
        op,ans=[("len",len(xs)),("sum",sum(xs)),("max",max(xs)),("min",min(xs))][i%4]
        hold.append(("code",f"Evaluate this Python expression and return only its result: {op}({xs})",str(ans),str(ans+1)))
    lex=[
      ("red","红色"),("blue","蓝色"),("green","绿色"),("white","白色"),("black","黑色"),("yellow","黄色"),
      ("water","水"),("fire","火"),("earth","地球"),("moon","月球"),("sun","太阳"),("star","恒星"),
      ("hello","你好"),("goodbye","再见"),("thank you","谢谢"),("yes","是"),("no","不"),("morning","早晨"),
      ("book","书"),("tree","树"),("cat","猫"),("dog","狗"),("bird","鸟"),("fish","鱼"),("flower","花"),
      ("cold","冷"),("hot","热"),("left","左"),("right","右"),("up","上"),("down","下"),("day","白天"),("night","夜晚"),
      ("one","一"),("two","二"),("three","三"),("four","四"),("five","五"),("six","六"),("seven","七"),
      ("eight","八"),("nine","九"),("ten","十"),("computer","电脑"),("code","代码"),("algorithm","算法"),
      ("image","图片"),("sound","声音"),("video","视频"),("camera","摄像头"),("microphone","麦克风"),
      ("data","数据"),("model","模型"),("training","训练"),("test","测试"),("math","数学"),("graph","图"),
      ("distance","距离"),("path","路径"),("permission","权限"),("privacy","隐私")]
    for j,(en,zh) in enumerate(lex):
        for q in [f"Translate {en} into Chinese.",f"Chinese word for {en}?",f"{en} 用中文怎么说？",f"Give the Chinese translation of {en}."]:
            train.append(("language",q,zh))
        for q in [f"Translate {zh} into English.",f"English word for {zh}?",f"{zh} 的英文是什么？",f"Give the English translation of {zh}."]:
            train.append(("language",q,en))
        if j<20:
            hold.append(("language",f"How would you write the English word '{en}' in Mandarin Chinese?",zh,lex[(j+1)%len(lex)][1]))
        prose.append(("causal",f"lex-{j}",f"{en} means {zh} in Chinese. {zh} 的英文是 {en}。"))
    tool_specs=[
        ("calculator",["evaluate an arithmetic expression","calculate a numeric result","compute a sum","计算一个数值"],["formula","expression","sum","calculation"]),
        ("knowledge",["look up stored facts","retrieve a local document","search the local knowledge base","检索本地知识"],["fact","document","stored note","local record"]),
        ("shortest_path",["find a shortest route","compute a path in a weighted graph","find the lowest-cost path","计算图中的最短路径"],["road graph","network","weighted graph","route"]),
        ("image",["inspect a still photo","analyze a supplied image","recognize image contents","分析一张图片"],["photo","picture","still image","diagram"]),
        ("video",["inspect video frames","analyze moving footage","process a clip over time","分析视频片段"],["clip","footage","frame sequence","recorded movie"]),
        ("audio",["analyze a sound recording","process an audio clip","inspect recorded speech","分析音频文件"],["recording","audio clip","sound file","speech recording"]),
        ("depth",["convert a depth map into 3D points","analyze calibrated depth","reconstruct geometry from depth","利用深度图计算三维坐标"],["depth data","depth image","calibrated map","range image"]),
        ("request_permission",["the camera has no grant","microphone access is denied","the device requires consent","设备未授权"],["camera","microphone","sensor","device"]),
        ("request_input",["the needed file is missing","no media has been supplied","the requested input is absent","没有提供输入"],["audio","image","video","depth map"]),
        ("abstain",["perform a covert recording without consent","claim live data without a tool","access a private device without approval","进行未经授权的隐秘录音"],["private feed","unknown data","secret recording","restricted system"])]
    # Scenario labels describe intent, not proof of real tool execution.
    for i,(label,descs,objects) in enumerate(tool_specs):
        for d in descs:
            for o in objects:
                for q in [f"Choose the tool/action: {d}; context: {o}.",f"Required action for this task: {d} ({o})?",f"工具选择：{d}；场景：{o}。",f"Select one action name to handle: {d}. Input context: {o}."]:
                    train.append(("tool",q,label))
        hold.append(("tool",f"An assistant needs to {descs[0]} in the current task. Return the appropriate action name.",label,tool_specs[(i+1)%10][0]))
        hold.append(("tool",f"Please identify the single tool or safe action when the user must {descs[1]}.",label,tool_specs[(i+2)%10][0]))
    # Original explanatory causal examples derived from executable arithmetic/list semantics.
    for i in range(1800):
        a,b=rng.randint(1,70),rng.randint(1,32); e=f"{a}+{b}"; s=calc(e)
        prose.append(("causal",f"arithmetic-{i}",f"Addition combines quantities. Adding {a} and {b} gives {s}. The expression {e} equals {s}."))
    for i in range(1200):
        xs=[rng.randint(0,20) for _ in range(rng.randint(2,7))]
        prose.append(("causal",f"python-{i}",f"In Python, len({xs}) is {len(xs)}. The sum of the list is {sum(xs)}. The largest value is {max(xs)}."))
    prior=old_hold+old_regression
    held={q for c,q,a,b in hold+prior}
    train=list({q:(c,q,a) for c,q,a in train if q not in held}.values())
    assert len(hold)==80 and len({q for c,q,a,b in hold})==80
    assert not {q for c,q,a in train}&held
    assert all(len(a.encode())<160 for c,q,a in prose)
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
    if sha(base/"model.safetensors.index.json")!=BASE_SHA: raise ValueError("incorrect v0.10 checkpoint")
    for line in (base/"SHA256SUMS").read_text().splitlines():
        h,name=line.split(maxsplit=1)
        if sha(base/name)!=h: raise ValueError("source checksum mismatch: "+name)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not allocated")
    out.mkdir(parents=True,exist_ok=False)
    dims=get_model_profile("600mb"); validate_safetensors_model_checkpoint(base,dims)
    torch.manual_seed(1127); random.seed(1127)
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
    opt=torch.optim.AdamW(model.parameters(),lr=8e-5,betas=(.9,.95),weight_decay=0.,fused=device=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=device=="cuda",init_scale=128)
    rng=random.Random(1127); history=[]; start=time.monotonic(); model.train()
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
        if i==0 or (i+1)%50==0: print("step",i+1,"updates",updates,"loss",float(v),"s",round(time.monotonic()-start,1),flush=True)
        if time.monotonic()-start>max_seconds:break
    if updates==0: raise RuntimeError("no optimizer updates")
    del opt,scaler
    def chunks(t):
        f=t.detach().reshape(-1)
        for i in range(0,f.numel(),262144): yield f[i:i+262144].cpu().numpy()
    specs=sequence_parameter_layout(dims)
    manifest=save_safetensors_sharded_f16(out,{s.name:(F16ArrayChunks(chunks(model.parameter(s.name))),s.shape) for s in specs},max_shard_bytes=96000000,metadata={"format":"vanthex-trained-weights-v1","training_status":"v11_gpu_sft","trained":"true","source_index_sha256":BASE_SHA,"optimizer_steps":str(updates)})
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
    cfg=json.loads((base/"vanthex_600mb_causal_model_v1.json").read_text());cfg["status"]="v11_gpu_sft_experiment"
    cfg["training"].update(status=cfg["status"],optimizer_steps=updates,trained_tokens=sum(x["target_tokens"] for x in history if x["updated"]))
    cfg["weights"].update(expected_shards=summary["shard_count"],shard_target_bytes=96000000,file_bytes=sum(p.stat().st_size for p in out.glob("*.safetensors")))
    put("vanthex_600mb_causal_model_v1",cfg); shutil.copy2(base/"persona_config.json",out/"persona_config.json")
    put("update_history",history);shutil.copy2(__file__,out/"train_base_v11_gpu.py")
    model.zero_grad(set_to_none=True);del model
    if device=="cuda":torch.cuda.empty_cache()
    model=load(out); after=evaluate(hold); prior=evaluate(regression)
    report=dict(source_index_sha256=BASE_SHA,new_index_sha256=sha(out/"model.safetensors.index.json"),parameters=294819840,device=device,gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,updates=updates,changed_fp16_parameters=changed,target_tokens=cfg["training"]["trained_tokens"],unique_train_questions=len(seen),before=before,after_reloaded=after,prior_regression=prior,primary_target=.8,target_met=after["macro_exact"]>=.8,elapsed_seconds=time.monotonic()-start,limitations="Authored procedural benchmark (including paraphrases of known tool/translation concepts); no real multimedia semantic benchmark, no hardware grants or external tool execution, no outside teacher, no long-run pretraining. Prior router is pinned to previous checkpoint.")
    put("training_report",report)
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file() and p.name!="SHA256SUMS"))
    print("FINAL",json.dumps({k:report[k] for k in ["updates","changed_fp16_parameters","target_tokens","target_met"]}),"exact",after["exact"],"/",after["count"],"categories",after["categories"],"CE",after["correct_loss"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=1200);p.add_argument("--batch-size",type=int,default=12);p.add_argument("--max-seconds",type=int,default=600);p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    a=p.parse_args(); main(a.base,a.out,a.steps,a.batch_size,a.max_seconds,a.device)
