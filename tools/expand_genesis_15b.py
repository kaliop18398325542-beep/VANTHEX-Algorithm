"""VANTHEX 1.494B depth expansion from exact v12 plus active-head SFT.
New pre-norm blocks begin as exact identity residuals: input projections use
the repository initializer, both terminal residual projections start at zero.
No repeated learned blocks, no filler tensors, no external model.
"""
import json,sys,hashlib,shutil
from pathlib import Path
import numpy as np
from vanthex_algorithm.training.model_profile import SequenceModelDimensions,sequence_parameter_layout,sequence_parameter_count
from vanthex_algorithm.training.safetensors_io import SafeTensorFile,F16ArrayChunks,save_safetensors_sharded_f16
from vanthex_algorithm.training.parameter_layout import validate_safetensors_model_checkpoint
from vanthex_algorithm.training.weight_init import _numpy_chunks
base,stage1,stage0,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
source=json.loads((base/'model.safetensors.index.json').read_text())
report=json.loads((stage1/'training_report.json').read_text())
assert sha(base/'model.safetensors.index.json')==report['source_index_sha256']
def maps(path):
 with SafeTensorFile(path) as f:
  return {n:(path,f.data_start+s['data_offsets'][0],s['shape']) for n,s in f.tensors.items()}
sources={}
for rec in source['shards']:
 path=base/rec['file'];assert sha(path)==rec['sha256'];sources.update(maps(path))
patch=maps(stage1/'output-head-active-259.safetensors')
def arr(entry):
 p,o,s=entry;return np.memmap(p,mode='r',dtype='<f2',offset=o,shape=s)
dims=SequenceModelDimensions(32768,1280,4096,82,20,4096)
seed=20261220
rng=np.random.default_rng(seed)
def chunks(spec):
 n=spec.name
 if n in sources:
  m=arr(sources[n])
  if n=='output.weight':
   a=arr(patch['output.weight.active'])
   for i in range(0,m.shape[0],16):
    x=m[i:i+16].copy();x[:,:259]=a[i:i+16];yield x.reshape(-1)
  elif n=='output.bias':
   x=m.copy();x[:259]=arr(patch['output.bias.active']);yield x
  else:
   flat=m.reshape(-1)
   for i in range(0,flat.size,262144):yield flat[i:i+262144]
 elif n.endswith(('.attention.output.weight','.feedforward_out.weight')):
  # Pre-norm residual branches output exactly zero on all finite inputs.
  for i in range(0,spec.parameter_count,262144):yield np.zeros(min(262144,spec.parameter_count-i),np.float32)
 else:
  yield from _numpy_chunks(spec,rng,dims,262144)
specs=sequence_parameter_layout(dims)
tensors={s.name:(F16ArrayChunks(chunks(s)),s.shape) for s in specs}
print('writing',sequence_parameter_count(dims),'parameters',flush=True)
manifest=save_safetensors_sharded_f16(out,tensors,max_shard_bytes=96000000,metadata={'architecture':'VANTHEX causal pre-norm','status':'depth-expanded initialization plus small trained output head'})
print('written',len(manifest['shards']),'shards',flush=True)
verified=validate_safetensors_model_checkpoint(out,dims)
assert verified['parameter_count']==1494492160
# Verify that all additional residual output matrices and biases are exactly zero,
# and inherited tensors except the trained head preserve byte-identical values.
outmap={}
for r in manifest['shards']:outmap.update(maps(out/r['file']))
assert len(outmap)==len(specs)
inherited=0; new_zero=0
for s in specs:
 n=s.name
 if n in sources and n not in ('output.weight','output.bias'):
  assert np.array_equal(arr(sources[n]),arr(outmap[n]));inherited+=1
 elif n not in sources and n.endswith(('.attention.output.weight','.attention.output.bias','.feedforward_out.weight','.feedforward_out.bias')):
  assert not np.any(arr(outmap[n]));new_zero+=1
assert np.array_equal(arr(outmap['output.weight'])[:,:259],arr(patch['output.weight.active']))
assert np.array_equal(arr(outmap['output.bias'])[:259],arr(patch['output.bias.active']))
assert np.array_equal(arr(outmap['output.weight'])[:,259:],arr(sources['output.weight'])[:,259:])
assert np.array_equal(arr(outmap['output.bias'])[259:],arr(sources['output.bias'])[259:])
cfg={'format':'vanthex-model-profile-v1','status':'expanded_initialization_with_limited_head_sft','model':{'architecture':'causal_sequence_foundation',**dims.__dict__,'position_embedding':'learned_absolute','normalization':'pre_layer_norm','feedforward_activation':'relu','causal_mask':True},'weights':{'dtype':'float16','parameter_count':sequence_parameter_count(dims),'estimated_weight_bytes':sequence_parameter_count(dims)*2,'shards':len(manifest['shards'])},'training':{'status':'20 head-only updates; newly added blocks not trained','source_index_sha256':report['source_index_sha256'],'seed':seed,'trainable_parameters':report['trainable_parameters']},'validation':{'inherited_unchanged_tensors':inherited,'identity_residual_zero_tensors':new_zero,'full_82_layer_forward_test':'not performed','layout_verified':True}}
(out/'model_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
for p in [base/'tokenizer.json',stage0/'persona_config.json',stage1/'training_report.json']:shutil.copy2(p,out/p.name)
(out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
print('VERIFIED',json.dumps(cfg),flush=True)
