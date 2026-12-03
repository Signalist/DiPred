"""Repeat the weighting control at all seeds and save held-out same-group results."""
import pandas as pd
import torch
from research.structured_residual.core import Native
from .data import OUT, CFG, CACHE, ids_for, subset, train_data
from .model import build
from .study import run, score


def main():
    Native()
    full,val=train_data()
    for seed in CFG['seeds'][1:]:
        run("flat.norm.sparse",seed,full,val)
    rows=[]
    held=subset(full,ids_for(full,"unseen"))
    from .metrics import rows as by_frame
    from .model import delta
    for design in ("few3","few6"):
        arm="flat.phys."+design
        for point,path in [("selected",OUT/f"{arm}-42.pt"),("last",CACHE/f"{arm}-42-last.pt")]:
            ck=torch.load(path,map_location="cuda")
            model=build("flat")
            model.load_state_dict(ck["model"])
            with torch.no_grad():
                h,b,y,meta=held
                d=torch.cat([delta(model,"flat",x,f,ck["mean"],ck["scale"]) for x,f in zip(h.split(12),b.split(12))])
                rows.append(by_frame(meta,y-b,d,method=arm,point=point))
    pd.concat(rows).to_csv(OUT/"same-group.csv.gz",index=False)


if __name__=="__main__":
    main()
