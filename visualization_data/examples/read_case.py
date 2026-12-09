"""Read local or GitHub-hosted cases with NumPy and the Python standard library."""
import argparse
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import numpy as np

HERE=Path(__file__).resolve().parents[1]
REPO="https://raw.githubusercontent.com/Signalist/DiPred"

class Dataset:
    def __init__(self, root=HERE, ref=None):
        self.root=Path(root)
        self.prefix=f"{REPO}/{ref}/visualization_data/" if ref else None

    def bytes(self,rel):
        if self.prefix:
            with urllib.request.urlopen(self.prefix+rel,timeout=45) as r:return r.read()
        return (self.root/rel).read_bytes()

    def json(self,rel):
        return json.loads(self.bytes(rel))

    @lru_cache(maxsize=24)
    def array(self,rel):
        with np.load(io.BytesIO(self.bytes(rel)),allow_pickle=False) as z:a=z["value"]
        key=hashlib.sha256(f"{a.dtype}/{a.shape}/".encode()+a.tobytes(order="C")).hexdigest()
        if Path(rel).stem!=key:raise ValueError(f"tensor checksum mismatch: {rel}")
        a.setflags(write=False)
        return a

    def find(self,task,method,geometry=None,file=None,role=None,seed=None,start=None):
        query=locals().copy();query.pop("self")
        rows=[r for r in self.json("manifest.json")["cases"] if all(v is None or r.get(k)==v for k,v in query.items())]
        if not rows:raise LookupError(query)
        return self.json(rows[0]["path"])

    def physical(self,case,key):
        return self.array(case["fields"][key])

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",default=HERE);cli.add_argument("--ref",help="Git branch or commit, e.g. CL")
    cli.add_argument("--task",default="B");cli.add_argument("--method",default="FIXED")
    cli.add_argument("--file",default="9843_0.5.h5");cli.add_argument("--seed",type=int,default=719)
    a=cli.parse_args();d=Dataset(a.root,a.ref);r=d.find(a.task,a.method,file=a.file,seed=a.seed)
    p=d.physical(r,"prediction");y=d.physical(r,"truth_future")
    print(r["file"],r["task"],p.shape,p.dtype,"physical MSE",np.mean((p.astype("f8")-y)**2))
