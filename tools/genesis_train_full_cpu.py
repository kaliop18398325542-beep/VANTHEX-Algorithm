"""Full 82-layer causal VANTHEX gradient training, memory-bounded FP32 math / FP16 checkpoint.
Exact gradients for active byte-token cross entropy. Layerwise SGD with norm clipping.
Original checkpoint remains untouched. No external model or borrowed training corpus.
"""
import argparse, hashlib, json, math, shutil, time
from pathlib import Path
import numpy as np
from vanthex_algorithm.training.safetensors_io import SafeTensorFile
from vanthex_algorithm.training.model_profile import SequenceModelDimensions
from vanthex_algorithm.training.parameter_layout import validate_safetensors_model_checkpoint

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def ln(x,g,b):
    c=x-x.mean(-1,keepdims=True); inv=1/np.sqrt((c*c).mean(-1,keepdims=True)+1e-5); n=c*inv
    return n*g+b,(n,inv,g)
def lnback(d,c):
    n,inv,g=c; v=d*g
    return inv*(v-v.mean(-1,keepdims=True)-n*(v*n).mean(-1,keepdims=True)),(d*n).sum(0),d.sum(0)
def softmax(x):
    x=x-x.max(-1,keepdims=True); e=np.exp(x);return e/e.sum(-1,keepdims=True)
def forward(h,w,H):
    L,D=h.shape; K=D//H;z,c1=ln(h,w['g1'],w['b1'])
    proj=[(z@w[x]+w[x+'b']).reshape(L,H,K).transpose(1,0,2) for x in ('q','k','v')]
    q,k,v=proj; scores=q@k.swapaxes(-1,-2)/math.sqrt(K); scores[:,np.triu_indices(L,1)[0],np.triu_indices(L,1)[1]]=-np.inf
    p=softmax(scores);a=p@v;t=a@w['o']+w['ob'][:,None,:];j=t.transpose(1,0,2).reshape(L,D)
    r=h+j@w['ao']+w['aob'];z2,c2=ln(r,w['g2'],w['b2'])
    f=z2@w['fi']+w['fib'];u=np.maximum(f,0);y=r+u@w['fo']+w['fob']
    return y,(z,c1,q,k,v,p,a,j,z2,c2,f,u)
def backward(d,w,c,H):
    z,c1,q,k,v,p,a,j,z2,c2,f,u=c;L,D=d.shape;K=D//H;g={}
    g['fo']=u.T@d;g['fob']=d.sum(0)
    df=(d@w['fo'].T)*(f>0);g['fi']=z2.T@df;g['fib']=df.sum(0)
    dr0,g['g2'],g['b2']=lnback(df@w['fi'].T,c2);dr=d+dr0
    g['ao']=j.T@dr;g['aob']=dr.sum(0)
    dt=(dr@w['ao'].T).reshape(L,H,K).transpose(1,0,2)
    g['o']=a.swapaxes(-1,-2)@dt;g['ob']=dt.sum(1)
    da=dt@w['o'].swapaxes(-1,-2)
    dp=da@v.swapaxes(-1,-2);dv=p.swapaxes(-1,-2)@da
    ds=p*(dp-(dp*p).sum(-1,keepdims=True))/math.sqrt(K)
    dq=ds@k;dk=ds.swapaxes(-1,-2)@q
    dz=np.zeros_like(z)
    for n,vv in [('q',dq),('k',dk),('v',dv)]:
        dvv=vv.transpose(1,0,2).reshape(L,D);g[n]=z.T@dvv;g[n+'b']=dvv.sum(0);dz+=dvv@w[n].T
    dh,g['g1'],g['b1']=lnback(dz,c1)
    return dr+dh,g
def gradcheck():
    rng=np.random.default_rng(6);D,H,F=4,2,6;h=rng.normal(size=(3,D));w={}
    shapes={'g1':(D,),'b1':(D,),'g2':(D,),'b2':(D,),**{n:(D,D) for n in ['q','k','v','ao']},**{n:(D,) for n in ['qb','kb','vb','aob','fob']},'o':(H,D//H,D//H),'ob':(H,D//H),'fi':(D,F),'fib':(F,),'fo':(F,D)}
    for n,s in shapes.items():w[n]=rng.normal(0,.2,s)
    y,c=forward(h,w,H);d=rng.normal(size=y.shape);dh,g=backward(d,w,c,H)
    errs=[]
    for n,arr in list(w.items())+[('input',h)]:
        for idx in [tuple(0 for _ in arr.shape),tuple(k-1 for k in arr.shape)]:
            prev=arr[idx];eps=1e-5;arr[idx]=prev+eps;plus=(forward(h,w,H)[0]*d).sum();arr[idx]=prev-eps;minus=(forward(h,w,H)[0]*d).sum();arr[idx]=prev
            numeric=(plus-minus)/(2*eps);analytic=(dh if n=='input' else g[n])[idx];errs.append(abs(numeric-analytic))
    assert max(errs)<1e-6, max(errs)
    return {'checked_coordinates':len(errs),'max_absolute_error':float(max(errs))}
class Store:
    def __init__(self,root):
        self.root=Path(root);self.manifest=json.loads((self.root/'model.safetensors.index.json').read_text());self.maps={};self.spec={}
        for r in self.manifest['shards']:
            p=self.root/r['file'];mm=np.memmap(p,dtype=np.uint8,mode='r+');self.maps[p.name]=mm
            with SafeTensorFile(p) as f:
                for n,s in f.tensors.items():self.spec[n]=(p.name,f.data_start+s['data_offsets'][0],s['shape'])
    def view(self,n):
        file,off,shape=self.spec[n];return np.ndarray(shape,dtype='<f2',buffer=self.maps[file],offset=off)
    def read(self,n):return self.view(n).astype(np.float32)
    def update(self,n,grad,lr,selection=None):
        a=self.view(n)
        if selection is not None:a=a[selection]
        new=(a.astype(np.float32)-lr*grad).astype(np.float16)
        if not np.isfinite(new).all():raise ArithmeticError(n+' nonfinite update')
        cnt=int(np.count_nonzero(new!=a))
        if selection is None:self.view(n)[...]=new
        else:self.view(n)[selection]=new
        return cnt
    def flush(self):
        for m in self.maps.values():m.flush()
    def block(self,i):
        p=f'blocks.{i}';mp={'g1':'norm1.gamma','b1':'norm1.beta','g2':'norm2.gamma','b2':'norm2.beta','ao':'attention.output.weight','aob':'attention.output.bias','fi':'feedforward_in.weight','fib':'feedforward_in.bias','fo':'feedforward_out.weight','fob':'feedforward_out.bias'}
        w={n:self.read(p+'.'+s) for n,s in mp.items()}
        for n,kind in [('q','query'),('k','key'),('v','value')]:
            w[n]=np.concatenate([self.read(f'{p}.attention.heads.{j}.{kind}.weight') for j in range(20)],axis=1)
            w[n+'b']=np.concatenate([self.read(f'{p}.attention.heads.{j}.{kind}.bias') for j in range(20)])
        w['o']=np.stack([self.read(f'{p}.attention.heads.{j}.output.weight') for j in range(20)]);w['ob']=np.stack([self.read(f'{p}.attention.heads.{j}.output.bias') for j in range(20)])
        return w,mp
    def update_block(self,i,g,mp,lr):
        norm=math.sqrt(sum(float(np.vdot(v,v)) for v in g.values()));rate=lr*min(1.,.5/max(norm,1e-12));p=f'blocks.{i}';changed=0;nonzero=0
        for n,s in mp.items():
            changed+=self.update(p+'.'+s,g[n],rate);nonzero+=int(np.count_nonzero(g[n]))
        for n,kind in [('q','query'),('k','key'),('v','value')]:
            for j in range(20):
                for suffix,grad in [('weight',g[n][:,j*64:(j+1)*64]),('bias',g[n+'b'][j*64:(j+1)*64])]:
                    changed+=self.update(f'{p}.attention.heads.{j}.{kind}.{suffix}',grad,rate);nonzero+=int(np.count_nonzero(grad))
        for j in range(20):
            for suffix,v in [('weight',g['o'][j]),('bias',g['ob'][j])]:
                changed+=self.update(f'{p}.attention.heads.{j}.output.{suffix}',v,rate);nonzero+=int(np.count_nonzero(v))
        return {'layer':i,'grad_norm':norm,'nonzero_gradient_elements':nonzero,'changed_fp16':changed}
def encode(q,a):
    pre=[1]+[b+3 for b in ('Q: '+q+'\nA: ').encode()];ans=[b+3 for b in a.encode()]+[2];return np.array(pre+ans[:-1]),np.array(ans),len(pre)-1
def run_row(s,row,train=False,lr=.002):
    q,a=row;ids,y,start=encode(q,a);L=len(ids)
    h=s.view('embedding.token.weight')[ids].astype(np.float32)+s.view('embedding.position.weight')[:L].astype(np.float32);states=[]
    for i in range(82):
        if train:states.append(h)
        w,_=s.block(i);h,_=forward(h,w,20)
    weights=s.view('output.weight')[:,:259].astype(np.float32);bias=s.view('output.bias')[:259].astype(np.float32)
    x=h[start:];p=softmax(x@weights+bias);loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean());acc=float((p.argmax(-1)==y).mean());result={'loss':loss,'token_accuracy':acc,'tokens':len(y)}
    if not train:return result
    p[np.arange(len(y)),y]-=1;p/=len(y)
    grad=np.zeros_like(h);grad[start:]=p@weights.T;gw=x.T@p;gb=p.sum(0)
    norm=math.sqrt(float(np.vdot(gw,gw)+np.vdot(gb,gb)));rate=lr*min(1.,.5/max(norm,1e-12))
    changed=s.update('output.weight',gw,rate,(slice(None),slice(259)))+s.update('output.bias',gb,rate,slice(259))
    layers=[]
    for i in reversed(range(82)):
        w,mp=s.block(i);_,c=forward(states[i],w,20);grad,g=backward(grad,w,c,20)
        r=s.update_block(i,g,mp,lr);layers.append(r)
        if i%20==0:print('backward layer',i,'changed',r['changed_fp16'],flush=True)
    unique,idx=np.unique(ids,return_inverse=True);tg=np.zeros((len(unique),1280),np.float32);np.add.at(tg,idx,grad)
    en=math.sqrt(float(np.vdot(tg,tg)+np.vdot(grad,grad)));rate=lr*min(1.,.5/max(en,1e-12))
    emb=s.update('embedding.token.weight',tg,rate,unique)+s.update('embedding.position.weight',grad,rate,slice(L))
    s.flush()
    result.update({'layers':layers,'output_changed':changed,'embedding_changed':emb,'changed_fp16':changed+emb+sum(r['changed_fp16'] for r in layers),'layers_with_updates':sum(r['changed_fp16']>0 for r in layers)})
    return result
def evaluate(s,rows):
    rs=[run_row(s,r) for r in rows];n=sum(r['tokens'] for r in rs)
    return {'loss':sum(r['loss']*r['tokens'] for r in rs)/n,'token_accuracy':sum(r['token_accuracy']*r['tokens'] for r in rs)/n,'tokens':n,'examples':rs}
def seal(s,report):
    s.flush()
    for r in s.manifest['shards']:r['sha256']=sha(s.root/r['file'])
    dump(s.root/'model.safetensors.index.json',s.manifest)
    config=json.loads((s.root/'model_config.json').read_text());config['status']='experimental_full_depth_cpu_sgd';config['training']['full_depth_updates']=len(report['steps']);config['training']['status']='limited full-depth SGD; not mature pretraining';dump(s.root/'model_config.json',config)
    dump(s.root/'full_training_report.json',report)
    (s.root/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(s.root.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('out');ap.add_argument('--steps',type=int,default=4);ap.add_argument('--lr',type=float,default=.002);a=ap.parse_args()
    print('gradient check',gc:=gradcheck(),flush=True)
    src=Path(a.source);out=Path(a.out);dims=SequenceModelDimensions(32768,1280,4096,82,20,4096)
    print('source',validate_safetensors_model_checkpoint(src,dims),flush=True);source_sha=sha(src/'model.safetensors.index.json')
    shutil.copytree(src,out);s=Store(out)
    # Distinct original questions, no external teacher, no game voice. Byte-token causal SFT.
    train=[('你是谁？','Genesis COXVBN'),('2+7=?','9'),('Shortest path, nonnegative edges?','Dijkstra'),('你的代号？','VANTHEX'),('BM25用于什么？','文本检索'),('摄像头未授权？','请求授权'),('3*8=?','24'),('Use BFS for what?','Unweighted shortest path.')]
    hold=[('项目代号是什么？','VANTHEX'),('4+6=?','10'),('Which tool ranks text by relevance?','BM25')]
    assert not {q for q,_ in train}&{q for q,_ in hold}
    report={'source_index_sha256':source_sha,'gradient_check':gc,'model_parameters':1494492160,'method':'full 82-layer causal backprop, SGD with per-block norm clip 0.5, FP32 compute FP16 storage, active 259 byte vocabulary','learning_rate':a.lr,'train':train,'holdout':hold,'steps':[]}
    report['before']=evaluate(s,hold);print('baseline',report['before'],flush=True)
    for i in range(a.steps):
        st=time.monotonic();r=run_row(s,train[i%len(train)],True,a.lr);r['step']=i+1;r['elapsed_seconds']=time.monotonic()-st;report['steps'].append(r)
        dump(out/'progress.json',report);print('step',i+1,{k:v for k,v in r.items() if k!='layers'},flush=True)
    report['after']=evaluate(s,hold)
    # Count exact final differences against original, not summed repeated changes.
    diff=0; layerdiff=[0]*82
    source=Store(src)
    for n in s.spec:
        a0=source.view(n).reshape(-1);a1=s.view(n).reshape(-1);c=0
        for i in range(0,len(a0),262144):c+=int(np.count_nonzero(a0[i:i+262144]!=a1[i:i+262144]))
        diff+=c
        if n.startswith('blocks.'):layerdiff[int(n.split('.')[1])]+=c
    report['final_changed_fp16_parameters']=diff;report['final_changed_by_layer']=layerdiff;report['layers_with_final_changes']=sum(v>0 for v in layerdiff);report['new_layers_with_final_changes']=sum(v>0 for v in layerdiff[12:]);report['generation_test']='not performed; teacher-forced metric only'
    (out/'progress.json').unlink();seal(s,report)
    print('VALIDATED',validate_safetensors_model_checkpoint(out,dims),flush=True)
    print('FINAL',json.dumps({k:v for k,v in report.items() if k not in ('steps','train','holdout')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
