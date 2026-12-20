"""Lossless checkpoint delta: XOR every shard byte against its exact parent, gzip, verify reconstruction.
The base must be obtained from its original checkpoint; no lossy conversion is performed.
"""
import argparse, gzip, hashlib,json,zipfile,shutil
from pathlib import Path
import numpy as np
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def xor(a,b):
 return np.bitwise_xor(np.frombuffer(a,np.uint8),np.frombuffer(b,np.uint8)).tobytes()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('base');ap.add_argument('checkpoint');ap.add_argument('output');a=ap.parse_args()
 base,ck,out=map(Path,(a.base,a.checkpoint,a.output));out.mkdir(exist_ok=True,parents=True)
 delta=out/'delta';delta.mkdir(exist_ok=True)
 index=json.loads((ck/'model.safetensors.index.json').read_text()); records=[]
 for r in index['shards']:
  n=r['file'];p=base/n;q=ck/n;assert p.stat().st_size==q.stat().st_size
  d=delta/(n+'.xor.gz')
  with p.open('rb') as f,q.open('rb') as g,gzip.open(d,'wb',compresslevel=5) as z:
   while x:=f.read(2**20):
    y=g.read(len(x));assert len(x)==len(y);z.write(xor(x,y))
   assert not g.read(1)
  h=hashlib.sha256()
  with p.open('rb') as f,gzip.open(d,'rb') as g:
   while x:=f.read(2**20):
    y=g.read(len(x));assert len(y)==len(x);h.update(xor(x,y))
   assert not g.read(1)
  assert h.hexdigest()==r['sha256']
  records.append({'file':n,'parent_sha256':sha(p),'trained_sha256':r['sha256'],'delta_file':d.name,'delta_sha256':sha(d),'delta_bytes':d.stat().st_size})
  print(n,d.stat().st_size,flush=True)
 manifest={'method':'gzip bytewise XOR, exact lossless recovery','parent_index_sha256':sha(base/'model.safetensors.index.json'),'trained_index_sha256':sha(ck/'model.safetensors.index.json'),'shards':records,'restore':'For each shard check parent_sha256 and delta_sha256, gzip-decompress delta then XOR corresponding bytes with exact parent shard; verify trained_sha256; use matching trained index and config.'}
 (out/'delta_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 # Group compressed shards into bounded ZIPs; no raw copyrighted voice material.
 items=list(delta.iterdir()); groups=[];group=[];size=0
 for p in sorted(items):
  if size+p.stat().st_size>95000000 and group:groups.append(group);group=[];size=0
  group.append(p);size+=p.stat().st_size
 if group:groups.append(group)
 for i,group in enumerate(groups):
  with zipfile.ZipFile(out/f'Genesis-1.5B-stage3-delta-{i+1:02d}-of-{len(groups):02d}.zip','w',zipfile.ZIP_STORED) as z:
   for p in group:z.write(p,p.name)
 with zipfile.ZipFile(out/'Genesis-1.5B-stage3-metadata.zip','w',zipfile.ZIP_DEFLATED) as z:
  z.write(out/'delta_manifest.json','delta_manifest.json')
  for p in ck.iterdir():
   if p.is_file() and p.suffix!='.safetensors':z.write(p,'checkpoint/'+p.name)
  for p in [Path(__file__),Path(__file__).with_name('genesis_train_full_cpu.py'),Path(__file__).with_name('genesis_restore_delta.py')]:z.write(p,p.name)
 print('VERIFIED',len(records),'shards',sum(x['delta_bytes'] for x in records),len(groups),'groups',flush=True)
if __name__=='__main__':main()
