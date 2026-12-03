"""Secondary coverage check, every complete non-overlapping H+Y pair on held trajectories."""
import json
import pandas as pd
import torch
from research.diffusion_ts.data import load_simple
from research.structured_residual.core import Native
from .data import OUT, CFG, ROOT, make
from .evaluate import load_fit
from .metrics import rows
from .model import delta


@torch.no_grad()
def main():
    lock = json.loads((OUT/"lock.json").read_text())
    ext=json.loads((OUT/"extended-lock.json").read_text())["design"]
    Native()
    refs=json.loads((ROOT/"metadata/manifest.json").read_text())["files"]
    cases = sorted(refs["calibration"]+refs["test"],key=lambda r:r["file"])
    h,b,y,meta=make("full-track",cases,lambda r: range(0,r["frames"]-39,40))
    records=[]
    for seed in CFG["seeds"]:
        m,mean,sd,_=load_simple(seed,"cuda")
        for method,spec in [("C0",(m,"flat",mean,sd)),("selected",load_fit(OUT/f"{lock['winner']}-{seed}.pt")),("extended",load_fit(OUT/f"extended-{ext}-{seed}.pt"))]:
            m,kind,mean,sd=spec
            d=torch.cat([delta(m,kind,x,p,mean,sd) for x,p in zip(h.split(12),b.split(12))])
            records.append(rows(meta,y-b,d,seed=seed,method=method,role="full_track"))
    pd.concat(records).to_csv(OUT/"full-track.csv.gz",index=False)


if __name__=="__main__":
    main()
