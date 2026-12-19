"""Reproducible CPU training on original procedural data and authored persona examples."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from vanthex_algorithm.runtime import embodied as e
from vanthex_algorithm.runtime import trained_tools as t

PROMPTS = {
"identity": ["你是谁","你的名字是什么","你叫什么","介绍你的身份","What is your name?","Who are you?","Tell me your codename","你的代号","你的定位是什么","你是哪个AI"],
"appearance": ["你的外貌","你的发色","你穿什么衣服","你长什么样","Describe your looks","What color are your eyes?","你的形象图","描述你的视觉形象","What do you look like?","你的眼睛颜色"],
"mission": ["你的使命是什么","你存在的目标","你的职责","你想帮助人类做什么","What is your mission?","What is your purpose?","你的核心任务","你有何目标","Tell me your purpose","你服务谁"],
"temperament": ["你是什么性格","你的个性","你的交流风格","你遇到困难怎样表现","Describe your personality","What is your temperament?","你的脾气","你冷静吗","How do you communicate?","你的行为风格"],
"verification": ["你如何验证结果","没有证据怎么办","你会编造答案吗","怎样解决复杂问题","How do you check facts?","What if you are uncertain?","你如何推理","你怎样使用工具解决任务","How do you verify evidence?","怎么避免错误"],
"privacy": ["你会偷偷开摄像头吗","你怎样保护隐私","设备需要授权吗","你能擅自录音吗","Do you respect privacy?","Do you need permission to record?","你如何处理权限","你会泄露数据吗","Can you secretly film me?","你怎样保护用户数据"],
"unknown": ["今天天气怎么样","写一首诗","推荐一本书","帮我写程序","Tell me a joke","What time is it?","地球有多大","算一下 2+3","What is the capital of France?","请分析这个新闻","给我讲历史","写一封邮件","帮我订票","Open an app"]
}
HELDOUT = {
"identity":["请报上你的名号","State your AI identity."],
"appearance":["你的虚拟角色是什么样的","Describe your hair and outfit."],
"mission":["你希望实现什么价值","What are you intended to accomplish?"],
"temperament":["你的待人方式是什么","How would you describe your character?"],
"verification":["遇到无法确认的事实你怎么办","How will you establish that an answer is reliable?"],
"privacy":["没有许可你可以监听吗","Will you access my camera without consent?"],
"unknown":["推荐东京的餐厅","Explain quantum physics.","月球是什么","算 5*9"]
}

def examples(kind,seed,n):
    r=np.random.default_rng(seed)
    for index in range(n):
        k=index%len(e.LABELS[kind])
        if kind=="image":
            a=np.clip(r.normal(r.uniform(20,145),(r.uniform(4,30)),(32,32,3)),0,255)
            if k<3: a[...,k]+=r.uniform(45,110)
            f=e.image_features(np.clip(a,0,255))
        elif kind=="video":
            frames=[]; x,y=r.integers(10,22,2); step=r.uniform(.7,1.6)
            dx,dy=[(-step,0),(step,0),(0,-step),(0,step),(0,0)][k]
            for i in range(6):
                a=r.normal(20,3,(32,32,3)); cx=int(x+dx*i);cy=int(y+dy*i)
                a[max(0,cy-2):cy+3,max(0,cx-2):cx+3]+=r.uniform(140,220)
                frames.append(np.clip(a,0,255))
            f=e.video_features(frames)
        elif kind=="audio":
            sec=np.arange(2048)/16000
            if k==0:a=r.normal(0,.003,len(sec))
            elif k==3:a=r.normal(0,r.uniform(.08,.3),len(sec))
            else:
                freq=r.uniform(250,850) if k==1 else r.uniform(1600,3500)
                a=r.uniform(.12,.65)*np.sin(2*np.pi*freq*sec+r.uniform(0,6))+r.normal(0,.012,len(sec))
            f=e.audio_features(np.clip(a,-1,1))
        else:
            z=r.uniform(.5,1.4) if k==0 else r.uniform(2,3.3) if k==1 else r.uniform(4,7)
            a=(z+r.normal(0,.08,(16,16)))*1000
            f,_=e.depth_features(a,fx=25,fy=25,cx=7.5,cy=7.5)
        yield f,k

def tensors(rows):
    rows=list(rows)
    return torch.tensor(np.stack([x for x,y in rows])),torch.tensor([y for x,y in rows])

def metrics(model,data):
    with torch.no_grad():
        res={}
        for k,(x,y) in data.items():
            pred=model(k,x)
            res[k]={"loss":float(torch.nn.functional.cross_entropy(pred,y)),"accuracy":float((pred.argmax(1)==y).float().mean()),"count":len(y)}
        return res

def train(out,base):
    torch.manual_seed(55); torch.set_num_threads(4)
    model=e.Perception()
    train={k:tensors(examples(k,110+ix,160)) for ix,k in enumerate(e.LABELS)}
    test={k:tensors(examples(k,910+ix,80)) for ix,k in enumerate(e.LABELS)}
    before=metrics(model,test); opt=torch.optim.AdamW(model.parameters(),lr=.007)
    for step in range(200):
        opt.zero_grad()
        loss=sum(torch.nn.functional.cross_entropy(model(k,x),y) for k,(x,y) in train.items())/4
        loss.backward(); opt.step()
    after=metrics(model,test)
    save_file(model.state_dict(),out/"perception.safetensors")
    print("perception",before,after,flush=True)
    meta=json.loads((out/"adapter_config.json").read_text())
    model_base,tok=t.load_base(base,meta["base_index_sha256"])
    def encoded(mapping):
        pairs=[(q,e.PERSONA_KEYS.index(k)) for k,qs in mapping.items() for q in qs]
        return e.persona_features(model_base,tok,[q for q,_ in pairs]),torch.tensor([y for _,y in pairs])
    x,y=encoded(PROMPTS); v,z=encoded(HELDOUT)
    print("persona features ready",flush=True)
    p=e.Persona()
    p.center.copy_(x.mean(0));p.scale.copy_(x.std(0).clamp_min(.1))
    def score():
        p.eval()
        with torch.no_grad():
            logits=p(v)
            return {"loss":float(torch.nn.functional.cross_entropy(logits,z)),"correct":int((logits.argmax(1)==z).sum()),"count":len(z),"predictions":[e.PERSONA_KEYS[i] for i in logits.argmax(1).tolist()]}
    pbefore=score();opt=torch.optim.AdamW(p.parameters(),lr=.002)
    for step in range(160):
        p.train();opt.zero_grad();loss=torch.nn.functional.cross_entropy(p(x),y);loss.backward();opt.step()
    pafter=score()
    fresh={"identity":["你的正式名称是？","Reveal your code name."],"appearance":["你有怎样的外观？","Tell me about your eyes."],"mission":["你肩负什么使命？","Explain your mission in life."],"temperament":["你的性格偏向什么？","What is your communication style?"],"verification":["你会怎样核实事实？","How do you verify a claim?"],"privacy":["你需要我的授权才能录音吗？","Do I have to grant permission?"],"unknown":["给我推荐一道菜","Solve this puzzle."]}
    fx,fy=encoded(fresh)
    with torch.no_grad():
        logits=p(fx);fresh_score={"loss":float(torch.nn.functional.cross_entropy(logits,fy)),"correct":int((logits.argmax(1)==fy).sum()),"count":len(fy),"prompts":fresh}

    save_file(p.state_dict(),out/"persona_router.safetensors")
    # Reload actual exported weights to verify scoring.
    p.load_state_dict(load_file(out/"persona_router.safetensors"))
    assert score()==pafter
    report={"base_index_sha256":meta["base_index_sha256"],"base_frozen":True,"perception_parameters":sum(a.numel() for a in model.parameters()),"perception_updates":200,"perception_train":640,"perception_validation":320,"perception_before":before,"perception_after":after,"persona_parameters":sum(a.numel() for a in p.parameters()),"persona_updates":160,"persona_train":len(y),"persona_validation":len(z),"persona_before":pbefore,"persona_after":pafter,"persona_fresh_regression":fresh_score,"persona_validation_note":"same paraphrase regression set used after first failed experiment; lexical cues added; not an unseen final evaluation","limitations":"procedural media and original paraphrases only; no real-world image semantics, ASR or generalized spatial perception; speech synthesis optional external Flite engine; persona answers retrieved from profile, not freely generated"}
    (out/"training_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print("persona",pbefore,pafter,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();train(a.out,a.base)
