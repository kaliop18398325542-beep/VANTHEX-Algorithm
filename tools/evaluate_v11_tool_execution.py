"""Measure free-generation routing followed by real repository tool execution.

No oracle routing, schema fallback, or score credit for unexecuted tool names.
Not a general multimodal or open-world benchmark.
"""
import argparse
import json
from pathlib import Path

import torch
from vanthex_algorithm.runtime.trained_tools import load_base, execute
from vanthex_algorithm.training.tokenizer import ByteTokenizer

# Newly authored requests not used as training question strings.
CASES = [
    ("Please work out 19+27 for me.", "calculator", "46"),
    ("What is 82-37?", "calculator", "45"),
    ("Find the product 13*12.", "calculator", "156"),
    ("计算表达式 (9+7)*3。", "calculator", "48"),
    ("Look up our local fact about the moon.", "knowledge", "moon"),
    ("Retrieve the stored information about photosynthesis.", "knowledge", "photosynthesis"),
    ("查询本地知识里的三角形。", "knowledge", "triangle"),
    ("Retrieve the note about binary.", "knowledge", "binary"),
    ("Find the shortest graph route from A to F.", "shortest_path", 7),
    ("Compute the least-cost route from B to E.", "shortest_path", 4),
    ("给出从 C 到 F 的最短路径。", "shortest_path", 4),
    ("Find the shortest path from D to F.", "shortest_path", 3),
]

@torch.inference_mode()
def generate(model, tokenizer, prompt, device):
    ids = [tokenizer.BOS_ID] + tokenizer.encode("Q: "+prompt+"\nA: ", add_special_tokens=False)
    out = []
    for _ in range(48):
        x = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device=="cuda"):
            h = model(x, return_hidden=True)[0,-1]
            logits = h @ model.parameter("output.weight")[:,:259] + model.parameter("output.bias")[:259]
        v = int(logits[2:259].argmax())+2
        if v == tokenizer.EOS_ID: break
        ids.append(v); out.append(v)
    return tokenizer.decode(out).strip()

def run(checkpoint, device):
    model, tokenizer = load_base(checkpoint)
    model = model.to(device).eval()
    rows = []
    for q, label, expected in CASES:
        # The model generates its own action. The expected action is never in the prompt.
        prediction = generate(model, tokenizer, "Return one tool/action name for this request: "+q, device)
        result = execute(q, prediction)
        answer = result.get("answer")
        value = answer.get("source") if label=="knowledge" and isinstance(answer,dict) else answer.get("distance") if label=="shortest_path" and isinstance(answer,dict) else answer
        ok = prediction==label and result.get("status")=="executed" and value==expected
        rows.append({"question":q,"expected_tool":label,"expected":expected,"generated_tool":prediction,"result":result,"correct":ok})
    return {"count":len(rows),"correct":sum(x["correct"] for x in rows),"records":rows}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    r=run(a.base,a.device)
    a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"correct":r["correct"],"count":r["count"],"generated":[x["generated_tool"] for x in r["records"]]},ensure_ascii=False))
