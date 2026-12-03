"""Frozen design comparison with the same 1,189 windows, loss, physical units and budget."""
import pandas as pd
import torch
import numpy as np
from research.structured_residual.core import Native
from research.residual_20to20.data import roles
from .data import OUT,CFG,base_data,make,confirm
from .extended import fit
from .evaluate import load_fit
from .model import delta
from .metrics import rows


def main():
    native=Native()
    fitdata=make("distributed",roles()["fit"],lambda r:np.linspace(0,r["frames"]-40,29).round().astype(int))
    val=base_data("selection")
    held=confirm()
    raw=[]
    for seed in CFG["seeds"]:
        name="distributed-2d"
        path=OUT/f"fixed-{name}-{seed}-3600.pt"
        if not path.exists():
            trace=fit(fitdata,val,native,name,seed,(3600,),kind="flat_common")
            trace.to_csv(OUT/f"architecture-{seed}.csv",index=False)
        m,kind,mu,sd=load_fit(path)
        assert kind=="flat_common"
        with torch.no_grad():
            for role,data in [("fit",fitdata),("selection",val),("confirmation",held)]:
                h,b,y,meta=data
                d=torch.cat([delta(m,kind,x,p,mu,sd) for x,p in zip(h.split(12),b.split(12))])
                raw.append(rows(meta,y-b,d,design=name,seed=seed,step=3600,role=role))
        print(seed,flush=True)
    d=pd.concat(raw)
    d.to_csv(OUT/"architecture-windows.csv.gz",index=False)
    d.groupby(["role","seed","file"])[["native","mse","A","Q"]].mean().to_csv(OUT/"architecture-files.csv")


if __name__=="__main__":
    main()
