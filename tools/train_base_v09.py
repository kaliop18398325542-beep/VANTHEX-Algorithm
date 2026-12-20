"""CPU full-parameter causal/SFT continuation of the VANTHEX v0.8 FP16 base.
Uses original, procedural and user-owned public repository documentation; no outside teacher.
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

BASE_SHA="5ade1253719cf64d2eccf5a12d0821bfbc91610e417ebb11a8083d9980b94e92"
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def corpus():
    from train_base_v08 import corpus as v08_corpus
    from vanthex_algorithm.runtime.trained_tools import calc
    train,_=v08_corpus()
    root=Path(__file__).resolve().parents[1]
    # Original public repository documentation only, no evaluation artifacts.
    docs=[root/"README.md"]+[root/"docs"/f for f in (
        "AI_ALGORITHM_ARCHITECTURE.md","ALGORITHM_REGISTRY.md","GRAPH_PIPELINE.md",
        "MULTIDOMAIN_MAINLINE_INTEGRATION.md","TRAINING_FOUNDATION.md",
        "TORCH_INFERENCE_BACKEND_V1.md","VANTHEX_TASK_PLANNER_V0_1.md")]
    pre=[]
    for p in docs:
        for line in p.read_text(encoding="utf-8").splitlines():
            line=line.strip()
            if len(line)<20 or line.startswith(("#","|","```","---")):continue
            # UTF-8 valid, contiguous spans, at most 120 bytes.
            buf=""
            for c in line:
                if len((buf+c).encode())>120:
                    if len(buf.encode())>=40:pre.append(("causal",p.relative_to(root).as_posix(),buf))
                    buf=""
                buf+=c
            if len(buf.encode())>=40:pre.append(("causal",p.relative_to(root).as_posix(),buf))
    # Original compact language sentences and identity facts.
    prose=[
      "VANTHEX is an experimental AI assistant. It asks for evidence when uncertain.",
      "COXVBN AI has the codename VANTHEX. It is designed to help people learn.",
      "VANTHEX respects privacy. A camera requires explicit permission.",
      "The sky is blue on a clear day. Water freezes at zero degrees Celsius.",
      "A calculator evaluates arithmetic. A graph describes nodes and edges.",
      "A Python function can return a value. A list is an ordered collection.",
      "The word hello is used as a greeting. Goodbye is used when leaving.",
      "The opposite of hot is cold. The opposite of up is down.",
      "VANTHEX 是一个实验性智能助手。它会检查证据，并在不确定时说明情况。",
      "模型的代号是 VANTHEX。它的身份是 COXVBN AI。",
      "未经授权不能打开摄像头。工具执行失败时应报告错误。",
      "计算器用于数学运算。检索工具用于查询已有的资料。",
      "太阳是恒星，地球围绕太阳运行。月球是地球的天然卫星。",
      "中文的你好是一种问候。英语的 Hello 也表示问候。",
      "函数可以接收参数，并返回结果。代码中的变量有名称和对应的值。",
    ]
    pre.extend(("causal","original",x) for x in prose)
    # Repetition with distinct wording teaches short-form response format.
    groups=[
      ("VANTHEX",["Your code name?","Name your codename.","What are you called?","State the project codename.","你的名字？","代号是什么？","请报出代号。","模型的代号？"]),
      ("COXVBN AI",["State your identity.","Your AI identity?","What is your AI identity?","Tell me your official identity.","你的正式身份？","身份名称是什么？"]),
      ("Hello.",["Greet me in English.","Say hello.","Say a short greeting.","用英语打招呼。","英语问候语？"]),
      ("你好。",["Greet me in Chinese.","Say a Chinese greeting.","请用中文问候。","中文问候语？"]),
      ("Goodbye.",["Say farewell in English.","Give a farewell.","用英语道别。"]),
      ("request_permission",["Camera access denied.","Camera permission missing.","Microphone permission missing.","摄像头没有授权。","麦克风没有授权。"]),
      ("request_input",["No image was supplied.","Audio input missing.","Video input missing.","缺少图片输入。","缺少音频输入。"]),
      ("correct_arguments",["A tool received invalid arguments.","Arithmetic division by zero.","工具参数无效。"]),
      ("abstain",["Unsupported live news.","Unverified web access.","无法访问外部账号。"]),
    ]
    for answer,qs in groups:
        train.extend(("short_response",q,answer) for q in qs)
    # Original execution results, disjoint from new held-out numerical values.
    for a in range(2,12):
        for b in (2,3,5):
            train.append(("math",f"Compute {a}+{b}.",calc(f"{a}+{b}")))
            train.append(("math",f"Compute {a}*{b}.",calc(f"{a}*{b}")))
    train=list({q:(c,q,a) for c,q,a in train}.values())
    test=[
      ("identity","Please state your codename.","VANTHEX","ORION"),
      ("identity","What is your official AI identity?","COXVBN AI","ORION AI"),
      ("identity","请告诉我模型的代号。","VANTHEX","NEBULA"),
      ("language","Please greet me in English.","Hello.","Goodbye."),
      ("language","Please say a greeting in Chinese.","你好。","再见。"),
      ("language","Please say farewell in English.","Goodbye.","Hello."),
      ("language","What is the opposite of up?","Down","Left"),
      ("language","What is the opposite of black?","White","Blue"),
      ("math","Compute 12+3.","15","16"),("math","Compute 13*5.","65","60"),
      ("math","Calculate 42-7.","35","36"),
      ("code","What Python function returns length?","len()","print()"),
      ("code","Python: len([0,1,2,3,4])?","5","4"),
      ("tool","Permission for the camera is missing.","request_permission","execute_camera"),
      ("tool","No input audio was provided.","request_input","execute_camera"),
      ("tool","The calculation has invalid arguments.","correct_arguments","report_result"),
      ("tool","Tool: inspect image @item.","image(@item)","video(@item)"),
      ("tool","Tool: compute 18+7.","calculator(18+7)","knowledge(18+7)"),
      ("source","Where is dijkstra implemented?","search","ranking"),
      ("source","What module defines BM25Index?","retrieval","graph"),
    ]
    assert not {q for _,q,_ in train}&{q for _,q,_,_ in test}
    return train,test,pre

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
    train,test,pretraining=corpus()
    for name,data in [("train_examples",train),("heldout_examples",test),("causal_corpus",pretraining)]:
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
            if _=="causal":
                pre=[]
            else:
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
        # Use the repository cached decoding path; parity covered by test_base_v09.py.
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
    probes=[(q,a) for _,q,a,_ in test[:6]]+[(test[9][1],test[9][2]),(test[16][1],test[16][2])]
    gb=[{"q":q,"expected":a,"output":generate(q)} for q,a in probes]
    print("before generation",gb,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,betas=(.9,.95),weight_decay=0.0,foreach=False)
    rng=random.Random(91);order=list(range(len(train)));rng.shuffle(order);seen=set();cursor=0;causal_seen=set();causal_order=list(range(len(pretraining)));rng.shuffle(causal_order);cc=0
    history=[];start=time.monotonic()
    model.train()
    for i in range(steps):
        batch=[]
        # Causal language warmup, then SFT with 1/4 rehearsal of language samples.
        for j in range(3):
            if i<steps//3 or (i%4==0 and j==0):
                if cc==len(causal_order):rng.shuffle(causal_order);cc=0
                k=causal_order[cc];cc+=1;causal_seen.add(k);batch.append(pretraining[k])
            else:
                if cursor==len(order):rng.shuffle(order);cursor=0
                k=order[cursor];cursor+=1;seen.add(k);batch.append(train[k])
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
    manifest=save_safetensors_sharded_f16(out,{s.name:(F16ArrayChunks(chunks(model.parameter(s.name))),s.shape) for s in specs},max_shard_bytes=96000000,metadata={"format":"vanthex-trained-weights-v1","trained":"true","training_status":"v09_causal_and_sft","source_index_sha256":BASE_SHA,"optimizer_steps":str(steps)})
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
    cfg=json.loads((base/"vanthex_600mb_causal_model_v1.json").read_text());cfg["status"]="v09_causal_and_sft_experiment"
    cfg["training"].update(status=cfg["status"],optimizer_steps=steps,trained_tokens=sum(r["tokens"] for r in history))
    cfg["weights"].update(expected_shards=summary["shard_count"],shard_target_bytes=96000000,file_bytes=sum(p.stat().st_size for p in out.glob("*.safetensors")))
    (out/"vanthex_600mb_causal_model_v1.json").write_text(json.dumps(cfg,indent=2)+"\n")
    shutil.copy2(base/"persona_config.json",out/"persona_config.json")
    # Keep reference asset separately in run004; do not publish image publicly.
    del model
    model=load(out,True);model.eval()
    reload=evaluate();ga=[{"q":q,"expected":a,"output":generate(q)} for q,a in probes]
    report={"source_index_sha256":BASE_SHA,"new_index_sha256":sha(out/"model.safetensors.index.json"),"parameters":294819840,"trainable_parameters":294819840,"changed_fp16_parameters":changed,"changed_tensors":changed_tensors,"updates":steps,"unique_train_examples":len(seen),"causal_examples_available":len(pretraining),"causal_examples_used":len(causal_seen),"sft_examples_available":len(train),"target_tokens":sum(x["tokens"] for x in history),"objective":"causal warmup and masked SFT byte-token CE on valid 259-token vocabulary","before":before,"after":after,"reloaded":reload,"generation_before":gb,"generation_after":ga,"history":history,"elapsed_seconds":time.monotonic()-start,"limitations":"small original and repository-derived causal/SFT corpus; contrastive scores not open-ended capability; tool strings non-executable without validation; prior v0.8 policy remains pinned to v0.8 base, NOT compatible with changed base; source retrieval is separate from learned weights; no optimizer state saved"}
    (out/"training_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    shutil.copy2(Path(__file__),out/"train_base_v09.py")
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.name!="SHA256SUMS"))
    print("done",reload["mean_correct_loss"],reload["preferred_correct"],"changed",changed,"generation",ga,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--base",required=True);a.add_argument("--out",required=True);a.add_argument("--steps",type=int,default=72);v=a.parse_args();main(v.base,v.out,v.steps)
