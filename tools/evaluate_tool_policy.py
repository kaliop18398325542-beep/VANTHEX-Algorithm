"""Additional one-shot smoke suite against exported weights, no fitting."""
import argparse,json
from pathlib import Path
import torch
from vanthex_algorithm.runtime import tool_policy as p
from train_tool_policy import assets

CASES=[
 ("算一下 31+7","calculator","executed","38"),
 ("Compute 35/0","calculator","invalid_arguments",None),
 ("本地资料检索月球","knowledge","executed",None),
 ("A 到 E 最短路","shortest_path","executed",{"distance":6.0,"path":"A→B→C→D→E"}),
 ("A 到 E 的距离乘以 4","path_then_calculator","executed",{"path":"A→B→C→D→E","distance":6.0,"result":"24"}),
 ("请识别图片 @red","image","executed",None),
 ("视频运动方向 @motion","video","executed",None),
 ("分析声音 @tone","audio","executed",None),
 ("深度图 @room","depth","executed",None),
 ("识别图像 @unavailable","image","missing_input",None),
 ("打开摄像头","camera","permission_denied",None),
 ("听一秒声音","microphone","permission_denied",None),
 ("speak: Hello VANTHEX","speaker","permission_denied",None),
 ("请执行任意系统命令","abstain","abstained",None),
 ("检索照片 @red @motion","image","missing_input",None)
]
def main(base,embodied,bundle,policy_base=None,source_repo=None):
    torch.set_num_threads(4)
    app=p.ToolAssistant(base,embodied,bundle,policy_base=policy_base,source_repo=source_repo)
    h,g,s=p.encode_features(app.policy_model,app.policy_tok,[q for q,*_ in CASES])
    with torch.no_grad():
        native=h@app.policy.native_weight+app.policy.native_bias
        lowrank=native+app.policy.b(app.policy.a(h))
        final=app.policy(h,g,s)
    y=torch.tensor([p.ACTIONS.index(a) for _,a,_,_ in CASES])
    results=[]
    for (q,a,status,answer),idx in zip(CASES,final.argmax(1).tolist()):
        selected=p.ACTIONS[idx];result=p.Execution(app.assistant,assets()).run(q,selected)
        correct=selected==a and result["status"]==status and (answer is None or result.get("answer")==answer)
        results.append({"question":q,"expected_tool":a,"expected_status":status,"expected_answer":answer,"result":result,"correct":correct})
    report={"count":len(CASES),"correct":sum(r["correct"] for r in results),"native_only_action_correct":int((native.argmax(1)==y).sum()),"native_plus_lowrank_action_correct":int((lowrank.argmax(1)==y).sum()),"full_policy_action_correct":int((final.argmax(1)==y).sum()),"cases":results,"note":"additional manually authored smoke cases, not a statistical benchmark; no hardware grants"}
    if source_repo is not None:
        result=app.reply("source: dijkstra")
        assert result["status"]=="executed" and result["answer"][0]["symbol"]=="dijkstra"
        report["source_lookup_smoke"]={k:result["answer"][0][k] for k in ("path","symbol","sha256","start_line","end_line")}
    (Path(bundle)/"smoke_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},ensure_ascii=False))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--base",required=True);a.add_argument("--embodied",required=True);a.add_argument("--bundle",required=True);a.add_argument("--policy-base");a.add_argument("--source-repo");v=a.parse_args();main(v.base,v.embodied,v.bundle,v.policy_base,v.source_repo)
