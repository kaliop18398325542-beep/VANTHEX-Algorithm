"""Restore stage3 from original stage2 checkpoint, extracted delta ZIPs, and metadata ZIP."""
import argparse,gzip,hashlib,json,shutil
from pathlib import Path
import numpy as np
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('parent');p.add_argument('delta_directory');p.add_argument('metadata_directory');p.add_argument('output');a=p.parse_args()
 parent,delta,meta,out=map(Path,(a.parent,a.delta_directory,a.metadata_directory,a.output));out.mkdir(exist_ok=False,parents=True)
 m=json.loads((meta/'delta_manifest.json').read_text())
 assert sha(parent/'model.safetensors.index.json')==m['parent_index_sha256']
 for r in m['shards']:
  src=parent/r['file']; d=delta/r['delta_file']; dst=out/r['file']
  assert sha(src)==r['parent_sha256'] and sha(d)==r['delta_sha256']
  with src.open('rb') as f,gzip.open(d,'rb') as g,dst.open('wb') as h:
   while b:=f.read(2**20):
    c=g.read(len(b));assert len(c)==len(b);h.write(np.bitwise_xor(np.frombuffer(b,np.uint8),np.frombuffer(c,np.uint8)).tobytes())
   assert not g.read(1)
  assert sha(dst)==r['trained_sha256']
 for file in (meta/'checkpoint').iterdir():shutil.copy2(file,out/file.name)
 assert sha(out/'model.safetensors.index.json')==m['trained_index_sha256']
 print('Restored byte-verified checkpoint',out)
if __name__=='__main__':main()
