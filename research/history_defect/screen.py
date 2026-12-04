"""Measure observed-only extrapolation skill and physical future residual alignment."""
import pandas as pd
import torch
from pathlib import Path
from research.dy_state.common import dataset
from .observer import defects,tokens

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"


@torch.inference_mode()
def run():
    rows=[]
    for role in ("fit","selection"):
        (h,b,y),cases=dataset("cross",role)
        for i,case in enumerate(cases):
            hh,bb,yy=[v[i:i+1].double() for v in (h,b,y)]
            # One-step audit: later observed inputs are revealed only in this diagnostic.
            for name in ("matched","mispaired","spatial-swap"):
                d=defects(hh[:,:,:10],hh[:,:,10:],name)
                inc=hh[:,:,10:]-hh[:,:,9:-1]
                rows.append(dict(role=role,file=case["file"],start=case["start"],phase="history",mode=name,
                      before=inc.square().mean().item(),after=d.square().mean().item()))
                d=defects(hh,bb,name)
                e=yy-bb
                for typ,vec in (("defect",d),("accumulated",d.cumsum(2))):
                    # Independent scalar oracle per spatial patch and lead, common across u,v.
                    u,v=tokens(vec),tokens(e)
                    dot=(u*v).mean((-1,-2));eng=u.square().mean((-1,-2));oracle=(dot.square()/eng.clamp_min(1e-30)).mean()
                    rows.append(dict(role=role,file=case["file"],start=case["start"],phase=typ,mode=name,
                         before=e.square().mean().item(),dot=dot.mean().item(),energy=eng.mean().item(),oracle=oracle.item()))
    df=pd.DataFrame(rows)
    out=[]
    for (phase,mode),group in df.groupby(["phase","mode"]):
        fit=group[group.role=="fit"]
        coef=fit["dot"].mean()/fit.energy.mean() if phase!="history" else 0.
        for role,g in group.groupby("role"):
            mse=g.before.mean()
            net=mse-g.after.mean() if phase=="history" else 2*coef*g["dot"].mean()-coef**2*g.energy.mean()
            out.append(dict(phase=phase,mode=mode,role=role,coef=coef,gain=100*net/mse,oracle=100*g.oracle.mean()/mse))
    df.to_csv(OUT/"screen-windows.csv.gz",index=False)
    a=pd.DataFrame(out);a.to_csv(OUT/"screen.csv",index=False)
    print(a.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
