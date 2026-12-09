"""Fetch a single frame/channel as plain CSV from local files or the GitHub Contents API."""
import argparse
import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"text"
class TextData:
    def __init__(self,root=ROOT,ref=None):
        self.root=Path(root);self.ref=ref
    @lru_cache(maxsize=64)
    def bytes(self,rel):
        if self.ref is None:return (self.root/rel).read_bytes()
        url="https://api.github.com/repos/Signalist/DiPred/contents/visualization_data/text/"+quote(rel)+"?ref="+quote(self.ref,safe="")
        with urlopen(Request(url,headers={"Accept":"application/vnd.github+json"}),timeout=45) as f:result=json.load(f)
        b=base64.b64decode(result["content"])
        blob=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
        if result["encoding"]!="base64" or len(b)!=result["size"] or blob!=result["sha"]:raise ValueError(f"incomplete GitHub payload: {rel}")
        return b
    def json(self,rel):return json.loads(self.bytes(rel))
    def case(self,task,method,file,seed=None,role=None,start=None):
        query=dict(task=task,method=method,file=file,seed=seed,role=role,start=start)
        rows=[e for e in self.json("index.json")["cases"] if all(v is None or e.get(k)==v for k,v in query.items())]
        if not rows:raise KeyError(query)
        return self.json(rows[0]["path"])
    @staticmethod
    def page_path(width,index,prefix="blocks"):
        return f"{prefix}/w{width}/g{index//256:04}/{index:06}.csv"
    @lru_cache(maxsize=64)
    def page(self,width,index,prefix):
        b=self.bytes(self.page_path(width,index,prefix));assert len(b)<=96000
        return b.splitlines()
    def plane(self,desc,indices=(),prefix="blocks"):
        dims=desc["shape"][:-2];i=int(np.ravel_multi_index(indices,dims)) if dims else 0
        h,w=desc["plane_shape"]
        parts=[]
        for p,first,count in desc["planes"][i]:
            lines=self.page(w,p,prefix)[first:first+count]
            parts.append(np.fromstring(b",".join(lines),dtype=desc["dtype"],sep=",").reshape(count,w))
        result=np.concatenate(parts,axis=0)
        if result.shape!=(h,w):raise ValueError("incomplete tensor plane")
        return result
    def frame(self,case,field,lead,channel):
        d=self.json(case["fields"][field]);c={"u":0,"v":1}[channel]
        if lead<1:raise ValueError("lead is one-based")
        if len(d["shape"])==4 and d["shape"][0]==2:loc=(c,lead-1)
        elif len(d["shape"])==5 and d["shape"][1:3]==[2,20]:loc=((lead-1)//20,c,(lead-1)%20)
        else:raise ValueError("For latent or region tensors, call plane() with indices for the documented shape")
        return self.plane(d,loc)
    def full(self,desc,prefix="blocks"):
        shape=desc["shape"];dims=shape[:-2]
        out=np.stack([self.plane(desc,idx,prefix) for idx in np.ndindex(*dims)])
        return out.reshape(shape)
    def frame_metrics(self,role,task,method,seed,file,start,window,channel,lead,study=None):
        group=next(g for g in self.json("metrics/index.json")["categories"] if g["role"]==role and g["task"]==task)
        row=next(e for e in self.json("metrics/"+group["path"]) if e["method"]==method and e["seed"]==seed and (study is None or e["study"]==study) and (e.get("origin") is None or e["origin"]==[file,start]))
        d=self.json("metrics/"+row["path"]);i=d["origins"].index([file,start])
        if not 1<=lead<=20 or window<1:raise ValueError("window and within-window lead are one-based")
        a=self.plane(d["frame"],(i,window-1,{"u":0,"v":1}[channel]),"metrics/blocks")
        return dict(zip(d["frame_columns"],a[lead-1].tolist()))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=ROOT);ap.add_argument("--ref")
    ap.add_argument("--task",default="B");ap.add_argument("--method",default="FIXED");ap.add_argument("--file",default="9843_0.5.h5")
    ap.add_argument("--seed",type=int);ap.add_argument("--role");ap.add_argument("--start",type=int)
    ap.add_argument("--field",default="prediction");ap.add_argument("--lead",type=int,default=180);ap.add_argument("--channel",choices=["u","v"],default="v")
    a=ap.parse_args();ds=TextData(a.root,a.ref);r=ds.case(a.task,a.method,a.file,a.seed,a.role,a.start)
    z=ds.frame(r,a.field,a.lead,a.channel)
    print(r["role"],r["start"],r["seed"],a.field,a.lead,a.channel,z.dtype,z.shape)
    np.savetxt("/dev/stdout",z,fmt="%.9g",delimiter=",")
