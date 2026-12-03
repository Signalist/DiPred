"""Post-confirmation attribution only. Fixed factorial using the seed-42 pilot duration."""
import pandas as pd
import torch
from research.structured_residual.core import Native
from research.residual_20to20.data import roles
from .data import OUT,CFG,base_data,confirm,make
from .extended import fit
from .evaluate import load_fit
from .metrics import rows
from .model import delta
import numpy as np


def main():
    native=Native()
    val=base_data("selection")
    designs={"sparse":base_data("fit"),"distributed":make("distributed",roles()["fit"],
             lambda r:np.linspace(0,r["frames"]-40,29).round().astype(int))}
    held=confirm()
    tables=[]
    steps=(900,3600)
    for design,data in designs.items():
        for seed in CFG["seeds"]:
            checkpoints=[OUT/f"fixed-{design}-{seed}-{step}.pt" for step in steps]
            if not all(p.exists() for p in checkpoints):
                log=fit(data,val,native,design,seed,steps)
                source=OUT/f"extended-{design}-{seed}.csv"
                if source.exists():
                    old=pd.read_csv(source).query("step<=3600")
                    np.testing.assert_allclose(old.selection_mse,log.selection_mse,rtol=1e-7)
                log.to_csv(OUT/f"factorial-{design}-{seed}.csv",index=False)
            for step,path in zip(steps,checkpoints):
                m,kind,mu,sd=load_fit(path)
                with torch.no_grad():
                    for role,panel in [("fit",data),("selection",val),("confirmation",held)]:
                        h,b,y,meta=panel
                        d=torch.cat([delta(m,kind,x,p,mu,sd) for x,p in zip(h.split(12),b.split(12))])
                        tables.append(rows(meta,y-b,d,design=design,seed=seed,step=step,role=role))
            print(design,seed,flush=True)
    raw=pd.concat(tables)
    raw.to_csv(OUT/"factorial-windows.csv.gz",index=False)
    files=raw.groupby(["design","step","role","seed","file"],as_index=False)[["native","mse","Q","A"]].mean()
    files.to_csv(OUT/"factorial-files.csv",index=False)
    print(files.groupby(["role","design","step"])[["native","mse","Q","A"]].mean().to_string())


if __name__=="__main__":
    main()
