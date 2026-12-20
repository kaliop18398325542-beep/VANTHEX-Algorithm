"""Read-only, evidence-backed catalog of repository Python source symbols."""
from __future__ import annotations
import ast
import hashlib
import re
from pathlib import Path
from ..algorithms.retrieval import BM25Index

def _tokens(text):
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]",text.lower())

class SourceIndex:
    """Index source without importing or executing it. Pass trusted checkout root."""
    def __init__(self,root):
        root=Path(root).resolve()
        src=(root/"src"/"vanthex_algorithm").resolve()
        if not src.is_dir() or not src.is_relative_to(root):
            raise ValueError("expected trusted repository checkout")
        self.symbols={};self.files={}
        for p in sorted(src.rglob("*.py")):
            if p.is_symlink() or not p.resolve().is_relative_to(src):continue
            raw=p.read_bytes();path=p.relative_to(root).as_posix()
            code=raw.decode("utf-8");tree=ast.parse(code,filename=path)
            digest=hashlib.sha256(raw).hexdigest()
            self.files[path]=digest
            lines=code.splitlines()
            def add(node,prefix=""):
                name=prefix+node.name
                key=path+":"+name
                if key in self.symbols:key+=":"+str(node.lineno)
                doc=ast.get_docstring(node) or ""
                self.symbols[key]={"path":path,"symbol":name,"start_line":node.lineno,"end_line":node.end_lineno,"sha256":digest,"docstring":doc,"source":"\n".join(lines[node.lineno-1:node.end_lineno])}
            for node in tree.body:
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                    add(node)
                    if isinstance(node,ast.ClassDef):
                        for member in node.body:
                            if isinstance(member,(ast.FunctionDef,ast.AsyncFunctionDef)):add(member,node.name+".")
        docs=[(k," ".join([v["symbol"]]*4+[v["path"],v["docstring"],v["source"][:1500]])) for k,v in self.symbols.items()]
        self.index=BM25Index(docs,tokenizer=_tokens)
    def lookup(self,query,limit=5):
        if not isinstance(query,str) or not query.strip() or len(query)>250:raise ValueError("bounded query required")
        if type(limit) is not int or not 1<=limit<=10:raise ValueError("limit 1..10")
        # Exact names rank first; approximate search only sees indexed sources.
        exact=[(k,1.0) for k,v in self.symbols.items() if v["symbol"].casefold()==query.strip().casefold()]
        hits=exact or self.index.search(query,limit=limit)
        return [{**self.symbols[k],"match_score":score} for k,score in hits[:limit]]
    def summary(self):
        return {"files":len(self.files),"symbols":len(self.symbols),"scope":"Python source package, top level functions/classes and direct methods"}

def main():
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument("--repo",required=True);p.add_argument("query");a=p.parse_args()
    idx=SourceIndex(a.repo)
    print(json.dumps({"catalog":idx.summary(),"results":idx.lookup(a.query)},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
