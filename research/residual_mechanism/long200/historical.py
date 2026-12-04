"""Re-issue the published single-seed CORR nnfree on the current registered 200-frame cases."""
import numpy as np
import pandas as pd
import torch
from research.simpleres_regression.corr import load_net
from flow import blocks
from research.structured_residual.core import Native
from research.residual_20to20.data import digest
from ..common import base_model,ROOT,configure,write_json
from .data import LONG,get
from .roll import collect
from .evaluate import RAW,scores


@torch.no_grad()
def main():
    configure()
    native=Native()
    model=load_net("nnfree",20,42)
    rows=[]
    weights=ROOT/"Corrector-no-gt/models/nnfree_s20_seed42_r1.pt"
    for role in ("selection","assessment","confirmation"):
        h,_,y,meta=get(role)
        h,y=h.cuda(),y.cuda()
        local=collect(native,h,base_model(42))[3]
        issued=torch.cat([torch.stack([p for t,h,b,p in blocks(native,part,200,20,model)],1) for part in h.split(12)])
        raw=scores(issued,local,local,y)
        files=np.array([r["file"] for r in meta])
        np.savez_compressed(RAW/f"{role}-20-corr-42.npz",**raw,trajectory=files,start=np.array([r["start"] for r in meta]))
        for name in ["native","simple","pdf","trajectory_direct","trajectory_anchor","trajectory_recent"]:
            with np.load(RAW/f"{role}-20-{name}-42.npz") as cmp:
                for seg,i,j in [("all",0,200),("first20",0,20),("last40",160,200)]:
                    data=[v[:,:,i:j] for v in (raw["mse"],cmp["mse"])]
                    a,b=[np.array([v[files==f].mean(dtype="d") for f in sorted(set(files))]) for v in data]
                    draws=np.random.default_rng(12079).integers(len(a),size=(5000,len(a)))
                    ratio=100*(1-b[draws].mean(1)/a[draws].mean(1))
                    rows.append(dict(role=role,segment=seg,comparison=name,reference="corr_nnfree_42",seed=42,corr=a.mean(),
                           mse=b.mean(),gain=100*(1-b.mean()/a.mean()),lo=np.quantile(ratio,.025),hi=np.quantile(ratio,.975)))
    pd.DataFrame(rows).to_csv(LONG/"historical-comparison.csv",index=False)
    write_json(LONG/"historical-identity.json",dict(seed=42,checkpoint=str(weights.relative_to(ROOT)),sha256=digest(weights),
               parameters=sum(p.numel() for p in model.parameters()),calls=10))


if __name__=="__main__": main()
