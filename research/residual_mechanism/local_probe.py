"""Compare patchwise displacement and departure oracles and measurable coherence."""
import pandas as pd
import torch
import torch.nn.functional as F
from .diagnose import OUT, directions
from research.dy_state.common import dataset


def tile_mean(x):
    return F.avg_pool3d(x, (4,4,4))


def run():
    rows=[]
    for role in ("fit","selection"):
        (hist,base,truth),cases=dataset("cross",role)
        for i,case in enumerate(cases):
            h,b,y=(v[i:i+1].double() for v in (hist,base,truth))
            err=y-b
            probes=directions(h,b)
            for name in ("observed_departure","time_curvature","horizontal_gradient","vertical_gradient","history_motion"):
                f=probes[name]
                dot=tile_mean(err*f).mean(1)
                energy=tile_mean(f.square()).mean(1)
                oracle=dot.square()/energy.clamp_min(1e-30)
                rows.append(dict(role=role,file=case["file"],start=case["start"],probe=name,
                                 native=err.square().mean().item(), explained=oracle.mean().item()))
            for name,field in (("time_mean_oracle",err.mean(2,keepdim=True)),
                               ("persistent_history",h[:,:,-1:]-b)):
                gain=(2*err*field-field.square()).mean()
                rows.append(dict(role=role,file=case["file"],start=case["start"],probe=name,
                                 native=err.square().mean().item(),explained=gain.item()))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"local-oracle.csv",index=False)
    means=df.groupby(["role","probe"])[["explained","native"]].mean()
    print(100*means.explained/means.native,flush=True)

if __name__=="__main__":
    run()
