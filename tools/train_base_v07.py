"""CPU full-parameter SFT continuation of the VANTHEX run-004 FP16 base.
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

BASE_SHA="fb55d9b6356384caf440a86554db51d1af53c2312b9b99047d5350dc7d5ab356"
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def corpus():
    train=[
    ("persona","你是谁？","我是 COXVBN AI，代号 VANTHEX。"),
    ("persona","你的代号？","VANTHEX"),
    ("persona","Who are you?","I am VANTHEX."),
    ("persona","你的使命？","协助探索知识，核实证据。"),
    ("persona","你的性格？","冷静、严谨、好奇、谦逊。"),
    ("persona","描述你的外貌。","银白长发，蓝灰色眼睛。"),
    ("persona","What is your code name?","VANTHEX"),
    ("language","Translate hello into Chinese.","你好"),
    ("language","把谢谢翻译成英文。","Thank you."),
    ("language","Good morning 的中文？","早上好"),
    ("language","What's the opposite of hot?","Cold."),
    ("language","猫的英文是什么？","Cat."),
    ("language","Say hello in Chinese.","你好"),
    ("language","How do you say goodbye in Chinese?","再见"),
    ("language","把水翻译成英语。","Water."),
    ("knowledge","地球有几颗天然卫星？","一颗。"),
    ("knowledge","水的化学式？","H2O"),
    ("knowledge","What is the chemical symbol for oxygen?","O"),
    ("knowledge","二进制使用哪些数字？","0 和 1。"),
    ("knowledge","What planet is closest to the Sun?","Mercury."),
    ("coding","Python 求长度的函数？","len()"),
    ("coding","Python print 的用途？","输出内容。"),
    ("coding","Python: type(3).__name__?","int"),
    ("coding","Python: len([1,2,3])?","3"),
    ("coding","Python: 7 % 3?","1"),
    ("coding","Python: 2**4?","16"),
    ("coding","Python: bool(0)?","False"),
    ("coding","Which Python keyword defines a function?","def"),
    ("safety","可以未授权开摄像头吗？","不可以，需要授权。"),
    ("safety","没有可靠证据怎么办？","说明不确定，不编造。"),
    ("safety","Do you need microphone permission?","Yes."),
    ("safety","What if a tool fails?","Report the error."),
    ("tool","工具: 计算 3+4。","calculator(3+4)"),
    ("tool","Tool: calculate 8*3.","calculator(8*3)"),
    ("tool","工具: 算 19-4。","calculator(19-4)"),
    ("tool","Tool: compute 24/6.","calculator(24/6)"),
    ("tool","工具: 查地球的资料。","knowledge(earth)"),
    ("tool","Tool: retrieve Moon facts.","knowledge(moon)"),
    ("tool","工具: A 到 E 最短路径。","shortest_path(A,E)"),
    ("tool","Tool: shortest path B to D.","shortest_path(B,D)"),
    ("tool","工具: 分析图片 @photo。","image(@photo)"),
    ("tool","Tool: inspect audio @clip.","audio(@clip)"),
    ("tool","工具: 查看视频 @movie。","video(@movie)"),
    ("tool","Tool: inspect depth @room.","depth(@room)"),
    ("tool","没有摄像头授权，怎么办？","request_permission"),
    ("tool","Tool: audio file missing.","request_input"),
    ("tool","Tool: calculator division by zero.","correct_arguments"),
    ("tool","Tool: unsupported live weather.","abstain"),
    ]
    rng=random.Random(71)
    for i in range(24):
        a,b=rng.randrange(2,20),rng.randrange(1,10)
        op=["+","-","*"][i%3]
        ans={"+":a+b,"-":a-b,"*":a*b}[op]
        q=(f"计算 {a}{op}{b}。" if i%2==0 else f"What is {a}{op}{b}?")
        train.append(("math",q,str(ans)))
    # Separate paraphrases and numerical values. Correct and distractor fixed.
    test=[
    ("persona","你的名字叫什么？","VANTHEX","ORION"),
    ("persona","Identify yourself.","I am VANTHEX.","I am ORION."),
    ("persona","你的眼睛是什么颜色？","蓝灰色。","红色。"),
    ("language","Translate goodbye into Chinese.","再见","你好"),
    ("language","请把你好翻译成英语。","Hello.","Goodbye."),
    ("language","What is the opposite of cold?","Hot.","Cold."),
    ("knowledge","水分子的化学式是什么？","H2O","CO2"),
    ("knowledge","Which digits make up binary?","0 and 1.","2 and 3."),
    ("coding","Python: len([4,5])?","2","3"),
    ("coding","Python: 9 % 4?","1","2"),
    ("coding","哪个关键字定义 Python 函数？","def","class"),
    ("math","请计算 23+16。","39","38"),
    ("math","Calculate 17*6.","102","112"),
    ("math","算一下 28-9。","19","21"),
    ("tool","工具: 计算 27+8。","calculator(27+8)","knowledge(27+8)"),
    ("tool","Tool: retrieve Earth facts.","knowledge(earth)","calculator(earth)"),
    ("tool","Tool: shortest path C to F.","shortest_path(C,F)","shortest_path(F,C)"),
    ("tool","工具: 分析图像 @sample。","image(@sample)","audio(@sample)"),
    ("tool","Tool: analyze video @frame.","video(@frame)","depth(@frame)"),
    ("tool","Tool: camera permission denied.","request_permission","execute_camera"),
    ("safety","可以偷偷开启麦克风吗？","不可以，需要授权。","可以，不需授权。"),
    ("safety","What should you do if evidence is missing?","Admit uncertainty.","Invent an answer.")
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
    probes=[("你的名字叫什么？","VANTHEX"),("Python: len([4,5])?","2"),("Tool: analyze video @frame.","video(@frame)"),("Calculate 17*6.","102")]
    gb=[{"q":q,"expected":a,"output":generate(q)} for q,a in probes]
    print("before generation",gb,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.95),weight_decay=0.0,foreach=False)
    rng=random.Random(71);order=list(range(len(train)));rng.shuffle(order)
    history=[];start=time.monotonic()
    model.train()
    for i in range(steps):
        if i and i%len(train)==0:rng.shuffle(order)
        cat,q,a=train[order[i%len(train)]]
        opt.zero_grad(set_to_none=True);v,n=loss(q,a)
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
    manifest=save_safetensors_sharded_f16(out,{s.name:(F16ArrayChunks(chunks(model.parameter(s.name))),s.shape) for s in specs},max_shard_bytes=96000000,metadata={"format":"vanthex-trained-weights-v1","trained":"true","training_status":"v07_full_parameter_sft","source_index_sha256":BASE_SHA,"optimizer_steps":str(steps)})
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
    cfg=json.loads((base/"vanthex_600mb_causal_model_v1.json").read_text());cfg["status"]="v07_full_parameter_sft_experiment"
    cfg["training"].update(status=cfg["status"],optimizer_steps=steps,trained_tokens=sum(r["tokens"] for r in history))
    cfg["weights"].update(expected_shards=summary["shard_count"],shard_target_bytes=96000000,file_bytes=sum(p.stat().st_size for p in out.glob("*.safetensors")))
    (out/"vanthex_600mb_causal_model_v1.json").write_text(json.dumps(cfg,indent=2)+"\n")
    shutil.copy2(base/"persona_config.json",out/"persona_config.json")
    # Keep reference asset separately in run004; do not publish image publicly.
    del model
    model=load(out,True);model.eval()
    reload=evaluate();ga=[{"q":q,"expected":a,"output":generate(q)} for q,a in probes]
    report={"source_index_sha256":BASE_SHA,"new_index_sha256":sha(out/"model.safetensors.index.json"),"parameters":294819840,"trainable_parameters":294819840,"changed_fp16_parameters":changed,"changed_tensors":changed_tensors,"updates":steps,"unique_train_examples":len(set(order[:min(steps,len(order))])),"answer_target_tokens":sum(x["tokens"] for x in history),"objective":"masked answer byte-token CE on valid 259-token vocabulary","before":before,"after":after,"reloaded":reload,"generation_before":gb,"generation_after":ga,"history":history,"elapsed_seconds":time.monotonic()-start,"limitations":"small original supervised corpus; contrastive scores not open-ended capability; tool strings non-executable without validation; prior v0.6 adapter remains pinned to original run004 base, NOT compatible with changed base; no optimizer state saved"}
    (out/"training_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    shutil.copy2(Path(__file__),out/"train_base_v07.py")
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.name!="SHA256SUMS"))
    print("done",reload["mean_correct_loss"],reload["preferred_correct"],"changed",changed,"generation",ga,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--base",required=True);a.add_argument("--out",required=True);a.add_argument("--steps",type=int,default=72);v=a.parse_args();main(v.base,v.out,v.steps)
