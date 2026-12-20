"""Constrained CPU supervised training using original VANTHEX pre-norm forward.
Only the 259 active byte-token output columns and their biases are updated.
No external model or audio is used. 82-layer expansion uses identity residuals.
"""
import hashlib,json,struct,sys,time
from pathlib import Path
import numpy as np
from vanthex_algorithm.training.safetensors_io import SafeTensorFile,save_safetensors_f16,F16ArrayChunks
from vanthex_algorithm.training.model_profile import SequenceModelDimensions,sequence_parameter_count
base=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
index=json.loads((base/'model.safetensors.index.json').read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for r in index['shards']:
 assert sha(base/r['file'])==r['sha256']
headers={}
for r in index['shards']:
 p=base/r['file']
 with SafeTensorFile(p) as f:
  for name,s in f.tensors.items():headers[name]=(p,f.data_start+s['data_offsets'][0],s['shape'])
def read(name):
 p,o,s=headers[name];return np.memmap(p,dtype='<f2',mode='r',offset=o,shape=s).astype(np.float32)
train=[("你是谁？","Genesis COXVBN"),("你的代号？","VANTHEX"),("你的创建者编号？","1501714139"),("你是什么身份？","算法继承者"),("无摄像头授权怎么办？","请求授权"),("无权重训练证据怎么办？","如实说明"),("Which algorithm finds a nonnegative shortest path?","Dijkstra"),("Which retrieval method ranks text?","BM25")]
hold=[("请说出正式名称。","Genesis COXVBN"),("项目代号是什么？","VANTHEX"),("GitHub 创作者编号是多少？","1501714139"),("没有麦克风权限时？","请求授权"),("Name the breadth-first search algorithm.","BFS"),("Text relevance search algorithm?","BM25")]
assert not {x[0] for x in train}&{x[0] for x in hold}
def pack(rows):
 seq=[]; targets=[]; masks=[]
 for q,a in rows:
  pre=[1]+[x+3 for x in ("Q: "+q+"\nA: ").encode()]; ans=[x+3 for x in a.encode()]+[2]; ids=pre+ans[:-1]
  seq.append(ids);targets.append(ans);masks.append((len(pre)-1,len(ids)))
 L=max(map(len,seq)); x=np.zeros((len(seq),L),dtype=np.int32)
 for i,s in enumerate(seq):x[i,:len(s)]=s
 return x,targets,masks
def layernorm(a,g,b):
 v=a-a.mean(-1,keepdims=True);return v/np.sqrt((v*v).mean(-1,keepdims=True)+1e-5)*g+b
def hidden(rows):
 ids,targets,masks=pack(rows);B,L=ids.shape;d=1280
 h=read('embedding.token.weight')[ids]+read('embedding.position.weight')[:L]
 mask=np.triu(np.ones((L,L),dtype=bool),1)
 for k in range(12):
  p=f'blocks.{k}'; z=layernorm(h,read(p+'.norm1.gamma'),read(p+'.norm1.beta'))
  qkv=[]
  for key in ['query','key','value']:
   w=np.concatenate([read(f'{p}.attention.heads.{j}.{key}.weight') for j in range(20)],axis=1)
   b=np.concatenate([read(f'{p}.attention.heads.{j}.{key}.bias') for j in range(20)])
   qkv.append((z@w+b).reshape(B,L,20,64).transpose(0,2,1,3))
  q,k0,v=qkv;score=(q@k0.swapaxes(-1,-2))/8;score=np.where(mask,-np.inf,score);score-=score.max(-1,keepdims=True); prob=np.exp(score);prob/=prob.sum(-1,keepdims=True)
  a=prob@v; w=np.stack([read(f'{p}.attention.heads.{j}.output.weight') for j in range(20)])
  b=np.stack([read(f'{p}.attention.heads.{j}.output.bias') for j in range(20)])
  a=(a@w+b[None,:,None,:]).transpose(0,2,1,3).reshape(B,L,d)
  h+=a@read(p+'.attention.output.weight')+read(p+'.attention.output.bias')
  z=layernorm(h,read(p+'.norm2.gamma'),read(p+'.norm2.beta'))
  h+=np.maximum(z@read(p+'.feedforward_in.weight')+read(p+'.feedforward_in.bias'),0)@read(p+'.feedforward_out.weight')+read(p+'.feedforward_out.bias')
  print('forward layer',k+1,flush=True)
 return np.concatenate([h[i,a:b] for i,(a,b) in enumerate(masks)]),np.concatenate(targets)
x,y=hidden(train);vx,vy=hidden(hold)
w=read('output.weight')[:,:259].copy();b=read('output.bias')[:259].copy();oldw=w.astype(np.float16);oldb=b.astype(np.float16)
def calc(x,y,w,b,grad=False):
 z=x@w+b;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
 loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean());acc=float((p.argmax(1)==y).mean())
 if grad:
  p[np.arange(len(y)),y]-=1;p/=len(y);return loss,acc,x.T@p,p.sum(0)
 return {'cross_entropy':loss,'teacher_forced_token_accuracy':acc,'tokens':len(y)}
before={'train':calc(x,y,w,b),'heldout':calc(vx,vy,w,b)}; print('before',before,flush=True)
hist=[]
for i in range(20):
 loss,acc,dw,db=calc(x,y,w,b,True)
 # SGD with clipped global norm, no optimizer state or external teacher.
 scale=min(1.,1./max(1e-12,float(np.sqrt((dw*dw).sum()+(db*db).sum()))))
 w-=.005*scale*dw;b-=.005*scale*db
 hist.append(loss)
w=w.astype(np.float16);b=b.astype(np.float16)
after={'train':calc(x,y,w.astype(np.float32),b.astype(np.float32)),'heldout':calc(vx,vy,w.astype(np.float32),b.astype(np.float32))}
def chunks(a):return F16ArrayChunks([a.reshape(-1)])
save_safetensors_f16(out/'output-head-active-259.safetensors',{'output.weight.active':(chunks(w),w.shape),'output.bias.active':(chunks(b),b.shape)})
report={'stage':'limited output-head SFT, not full model pretraining','source_index_sha256':sha(base/'model.safetensors.index.json'),'actual_updates':20,'trainable_parameters':int(w.size+b.size),'changed_fp16_parameters':int(np.count_nonzero(w!=oldw)+np.count_nonzero(b!=oldb)),'before':before,'after':after,'loss_history':hist,'train':train,'heldout':hold,'generation_test':'not performed','target_model_parameters':sequence_parameter_count(SequenceModelDimensions(32768,1280,4096,82,20,4096))}
(out/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('REPORT',json.dumps(report,ensure_ascii=False),flush=True)
