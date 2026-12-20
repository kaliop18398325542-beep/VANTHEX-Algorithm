"""Check actual checkpoint's cached decoder against full causal forward."""
import argparse,json
from pathlib import Path
import torch
from vanthex_algorithm.runtime.trained_tools import load_base
from vanthex_algorithm.training.torch_inference import new_torch_kv_cache,torch_forward_cached

def main(base,out):
    torch.set_num_threads(4)
    model,tok=load_base(base)
    prompts=["Q: Please state your codename.\nA: ","Q: 请告诉我模型的代号。\nA: "]
    results=[]
    with torch.no_grad():
        for q in prompts:
            ids=[tok.BOS_ID]+tok.encode(q,add_special_tokens=False)
            expected=model(torch.tensor(ids))[:,:259]
            cache=new_torch_kv_cache(model)
            actual=torch.stack([torch_forward_cached(model,z,cache)[:259] for z in ids])
            diff=(expected-actual).abs()
            # Same token decisions for non-tied maxima; tolerate FP32 reduction order.
            result={"prompt":q,"positions":len(ids),"maximum_absolute_logit_difference":float(diff.max()),
                    "mean_absolute_logit_difference":float(diff.mean()),
                    "argmax_matches":int((expected.argmax(1)==actual.argmax(1)).sum()),
                    "last_position_argmax_match":bool(expected[-1].argmax()==actual[-1].argmax())}
            results.append(result)
    report={"checkpoint":str(Path(base).name),"prompts":results,"scope":"actual checkpoint FP32 computation with exported FP16 parameters, valid byte IDs only"}
    Path(out).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(report,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",required=True);p.add_argument("--out",required=True);a=p.parse_args();main(a.base,a.out)
