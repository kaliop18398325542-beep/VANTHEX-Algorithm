"""VANTHEX frozen-base tool router, local-only allowlisted assistant."""
from pathlib import Path
import argparse, ast, hashlib, json, math, operator, re
import torch
from safetensors.torch import load_file
from vanthex_algorithm.training.profiles import get_model_profile
from vanthex_algorithm.training.parameter_layout import validate_safetensors_model_checkpoint
from vanthex_algorithm.training.torch_weight_backend import build_torch_sequence_foundation
from vanthex_algorithm.training.tokenizer import ByteTokenizer
from vanthex_algorithm.runtime.assistant import Tool, ToolRegistry
from vanthex_algorithm.algorithms.retrieval import BM25Index
from vanthex_algorithm.algorithms.search import dijkstra

LABELS = ["calculator","knowledge","shortest_path","path_then_calculator","abstain"]
MAX_BYTES=160
NEURAL_DIM=259*3
FEATURE_DIM=NEURAL_DIM+len(LABELS)-1
GRAPH={"A":[("B",2),("C",5)],"B":[("C",1),("D",4)],"C":[("D",1),("E",7)],"D":[("E",2),("F",6)],"E":[("F",1)],"F":[]}
FACTS={
 "earth":"地球 Earth 绕太阳公转；Earth orbits the Sun.",
 "moon":"月球 Moon 是地球的天然卫星；The Moon is Earth's natural satellite.",
 "water":"水 water 在标准大气压下的沸点是100摄氏度；water boils at 100 degrees Celsius at standard atmospheric pressure.",
 "python":"Python 中 list 是有序可变序列；a Python list is an ordered mutable sequence.",
 "triangle":"平面三角形 triangle 的内角和是180度；the angles of a planar triangle sum to 180 degrees.",
 "photosynthesis":"光合作用 photosynthesis 利用光能将二氧化碳和水转化为有机物并释放氧气（氧合光合作用）。",
 "binary":"二进制 binary 使用0和1两个数字；binary uses digits zero and one.",
 "jupiter":"木星 Jupiter 是太阳系体积最大的行星；Jupiter is the largest planet in the solar system.",
 "sound":"声音 sound 需要介质传播；sound requires a medium to travel.",
 "prime":"质数 prime 是大于1且只有1和自身两个正因数的整数。"
}
ALIASES={"earth":["地球","earth"],"moon":["月球","moon"],"water":["水的沸点","水沸腾","boiling water","water"],"python":["列表","python list","python"],"triangle":["三角形","triangle"],"photosynthesis":["光合作用","photosynthesis"],"binary":["二进制","binary"],"jupiter":["木星","jupiter"],"sound":["声音","sound"],"prime":["质数","prime"]}
def sha(path):
 with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def load_base(directory, expected_index=None):
 path=Path(directory)
 if expected_index and sha(path/"model.safetensors.index.json")!=expected_index:
  raise ValueError("base checkpoint does not match this adapter")
 dims=get_model_profile("600mb")
 validate_safetensors_model_checkpoint(path,dims)
 w={}
 index=json.loads((path/"model.safetensors.index.json").read_text())
 for rec in index["shards"]: w.update(load_file(path/rec["file"],device="cpu"))
 # Float32 computation uses exactly the exported FP16 values.
 model=build_torch_sequence_foundation({k:v.float() for k,v in w.items()},dims,trainable=False).eval()
 return model,ByteTokenizer(vocabulary_size=dims.vocabulary_size)

@torch.inference_mode()
def features(model,tok,texts,batch_size=8):
 result=[]
 for start in range(0,len(texts),batch_size):
  rows=[tok.encode(t) for t in texts[start:start+batch_size]]
  if any(len(r)>MAX_BYTES for r in rows): raise ValueError("query too long")
  lens=torch.tensor([len(r) for r in rows])
  width=int(lens.max())
  ids=torch.zeros(len(rows),width,dtype=torch.long)
  for i,r in enumerate(rows): ids[i,:len(r)]=torch.tensor(r)
  logits=model(ids)[...,:259].float()
  mask=torch.arange(width)[None,:]<lens[:,None]
  avg=(logits*mask[...,None]).sum(1)/lens[:,None]
  peak=logits.masked_fill(~mask[...,None],float("-inf")).max(1).values
  last=logits[torch.arange(len(rows)),lens-1]
  result.append(torch.cat([avg,peak,last],dim=-1).clone())
 return torch.cat([torch.cat(result), torch.tensor([schema_flags(t) for t in texts],dtype=torch.float32)*12],dim=1)

class Router(torch.nn.Module):
 def __init__(self):
  super().__init__()
  self.network=torch.nn.Sequential(torch.nn.Linear(FEATURE_DIM,64),torch.nn.GELU(),torch.nn.Linear(64,len(LABELS)))
  self.register_buffer("center",torch.zeros(FEATURE_DIM))
  self.register_buffer("scale",torch.ones(FEATURE_DIM))
 def forward(self,x):
  neural=(x[...,:NEURAL_DIM]-self.center[:NEURAL_DIM])/self.scale[:NEURAL_DIM]
  neural=torch.nn.functional.dropout(neural,p=0.35,training=self.training)
  return self.network(torch.cat([neural,x[...,NEURAL_DIM:]],dim=-1))

def calc(expression):
 if len(expression)>100: raise ValueError("expression too long")
 nodes=ast.parse(expression,mode="eval")
 if sum(1 for _ in ast.walk(nodes))>50: raise ValueError("expression too complex")
 ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
 def visit(n):
  if isinstance(n,ast.Constant) and type(n.value) in (int,float): value=n.value
  elif isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)): value=visit(n.operand)*(1 if isinstance(n.op,ast.UAdd) else -1)
  elif isinstance(n,ast.BinOp) and type(n.op) in ops: value=ops[type(n.op)](visit(n.left),visit(n.right))
  else: raise ValueError("unsupported arithmetic syntax")
  if not math.isfinite(value) or abs(value)>1e12: raise ValueError("value outside supported range")
  return value
 return format(visit(nodes.body),".12g")

def extract_expression(question):
 q=question.translate(str.maketrans({"×":"*","÷":"/","−":"-","（":"(","）":")"}))
 matches=[x.strip() for x in re.findall(r"[0-9().+*/\-\s]+",q) if re.search(r"\d\s*[+*/\-]|\)\s*[+*/\-]",x)]
 if len(matches)!=1: raise ValueError("provide exactly one explicit arithmetic expression")
 return matches[0].rstrip(".")

def words(text):
 return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]",text.lower())
INDEX=BM25Index(FACTS.items(),tokenizer=words)
def knowledge(query):
 # A known entity is required before retrieval; do not answer open-world questions.
 keys=[k for k,aliases in ALIASES.items() if any(a in query.lower() for a in aliases)]
 if len(keys)!=1: raise ValueError("unknown or ambiguous knowledge-base entity")
 key=keys[0]
 ranked=INDEX.search(" ".join(ALIASES[key]),limit=3)
 if not any(i==key for i,_ in ranked): raise ValueError("no relevant document")
 return {"source":key,"answer":FACTS[key]}
def route_graph(q):
 nodes=re.findall(r"(?<![A-Za-z])[A-F](?![A-Za-z])",q)
 if len(nodes)!=2: raise ValueError("specify exactly two graph vertices A-F")
 return {"start":nodes[0],"goal":nodes[1]}
def path(start,goal):
 r=dijkstra(GRAPH,start,goal)
 if r is None: raise ValueError("no directed path")
 cost,nodes=r
 return {"distance":cost,"path":"→".join(nodes)}
def chain_args(q):
    nodes=route_graph(q)
    hit=re.search(r"(?:distance|距离|路程)\s*(?:乘以|乘|加上|加|减去|减|除以|除|[+*/-])\s*(\d+(?:\.\d+)?)",q,re.IGNORECASE)
    if not hit: raise ValueError("provide an explicit operation on the path distance")
    raw=hit.group(0)
    op=next((v for k,v in [("乘","*"),("加","+"),("减","-"),("除","/"),("*","*"),("+","+"),("-","-"),("/","/")] if k in raw),None)
    if not op: raise ValueError("unsupported distance operation")
    return {**nodes,"operator":op,"operand":hit.group(1)}

def schema_flags(q):
    flags=[]
    try:
        ast.parse(extract_expression(q),mode="eval");flags.append(1)
    except (ValueError,SyntaxError):flags.append(0)
    flags.append(int(sum(any(a in q.lower() for a in aliases) for aliases in ALIASES.values())==1))
    try: route_graph(q); flags.append(1)
    except ValueError: flags.append(0)
    try: chain_args(q); flags.append(1)
    except ValueError: flags.append(0)
    # A request for the explicit second step is not a pure path request.
    if flags[3]: flags[2]=0
    return flags

def guarded_label(logits,question):
    mask=torch.tensor(schema_flags(question)+[1],device=logits.device,dtype=torch.bool)
    return logits.masked_fill(~mask,float("-inf")).softmax(-1)

def registry():
 r=ToolRegistry()
 r.register(Tool("calculator","Bounded arithmetic",lambda a:calc(a["expression"])))
 r.register(Tool("knowledge","BM25 local facts",lambda a:knowledge(a["query"])))
 r.register(Tool("shortest_path","Dijkstra on a fixed local graph",lambda a:path(a["start"],a["goal"])))
 return r

def execute(question, label, confidence=None):
 if label=="abstain": return {"tool":"abstain","answer":"没有足够信息或工具回答。","status":"abstained","confidence":confidence}
 try:
  if label=="calculator": args={"expression":extract_expression(question)}
  elif label=="knowledge": args={"query":question}
  elif label=="shortest_path": args=route_graph(question)
  elif label=="path_then_calculator":
   args=chain_args(question)
   reg=registry()
   first=reg.call("shortest_path",{"start":args["start"],"goal":args["goal"]})
   expr=f"({first['distance']}){args['operator']}{args['operand']}"
   second=reg.call("calculator",{"expression":expr})
   return {"tool":label,"arguments":args,"answer":{"path":first["path"],"distance":first["distance"],"result":second},"trace":[{"tool":"shortest_path","result":first},{"tool":"calculator","expression":expr,"result":second}],"status":"executed","confidence":confidence}
  else: raise ValueError("unknown tool")
  answer=registry().dispatch_json(json.dumps({"name":label,"arguments":args},ensure_ascii=False))
  return {"tool":label,"arguments":args,"answer":answer,"status":"executed","confidence":confidence}
 except (ValueError,KeyError,ZeroDivisionError,OverflowError,SyntaxError) as e:
  return {"tool":label,"answer":"无法可靠回答，请补充信息。","status":"refused","reason":str(e),"confidence":confidence}

def reply(model,tok,router,question):
 with torch.inference_mode():
  probs=guarded_label(router(features(model,tok,[question]))[0],question)
  i=int(probs.argmax())
  return execute(question,LABELS[i],float(probs[i]))

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--base",required=True)
 p.add_argument("--adapter",default=str(Path(__file__).with_name("tool_router.safetensors")))
 p.add_argument("question",nargs="+")
 a=p.parse_args()
 torch.set_num_threads(4)
 router=Router().eval()
 router.load_state_dict(load_file(a.adapter))
 meta=json.loads(Path(a.adapter).with_name("adapter_config.json").read_text())
 model,tok=load_base(a.base,meta["base_index_sha256"])
 print(json.dumps(reply(model,tok,router," ".join(a.question)),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
