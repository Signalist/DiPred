"""Signed, single-direction physical oracle and fit-only transfer probes."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from research.dy_state.common import dataset

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("MECHANISM_OUT", ROOT / "results"))


def directions(h, b):
    anchor = h[:, :, -1:]
    boundary = anchor - b
    def high(x):
        # Diagnostic contrast against the four actual neighbors (replicate edges).
        pad = torch.nn.functional.pad(x.flatten(0, 2)[:, None], (1, 1, 1, 1), mode="replicate")
        n = (pad[..., 1:-1, :-2] + pad[..., 1:-1, 2:] + pad[..., :-2, 1:-1] + pad[..., 2:, 1:-1]) / 4
        return x - n.reshape_as(x)
    prev = torch.cat((anchor, b[:, :, :-1]), dim=2)
    later = torch.cat((b[:, :, 1:], b[:, :, -1:]), dim=2)
    return {"observed_departure":boundary, "departure_detail":high(boundary),
            "backbone_detail":high(b), "history_motion":(anchor-h[:, :, -5:-4]).expand_as(b),
            "history_phase":h-b, "time_tangent":later-prev, "time_curvature":later+prev-2*b,
            "horizontal_gradient":torch.gradient(b,dim=-1)[0],
            "vertical_gradient":torch.gradient(b,dim=-2)[0]}


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    rows=[]
    for role in ("fit","selection"):
        (h,b,y),cases=dataset("cross",role)
        for i,case in enumerate(cases):
            inputs=[v[i:i+1].double() for v in (h,b,y)]
            error=inputs[2]-inputs[1]
            probes=directions(*inputs[:2])
            probes["oracle_previous_error"]=torch.cat((torch.zeros_like(error[:,:,:1]),error[:,:,:-1]),dim=2)
            for name,field in probes.items():
                a=(field*error).mean((-1,-2))[0]
                v=field.square().mean((-1,-2))[0]
                e=error.square().mean((-1,-2))[0]
                for c in range(2):
                    for t in range(20):
                        rows.append((role,case["file"],case["start"],name,c,t+1,float(a[c,t]),float(v[c,t]),float(e[c,t])))
    df=pd.DataFrame(rows,columns="role file start probe channel lead dot energy native".split())
    key=["probe","channel","lead"]
    fit=df[df.role=="fit"].groupby(key)[["dot","energy"]].mean()
    fit["coef"]=fit["dot"]/fit.energy.clip(lower=1e-30)
    df=df.merge(fit[["coef"]],on=key)
    df["oracle"]=df["dot"]**2/df.energy.clip(lower=1e-30)
    df["transfer"]=2*df.coef*df["dot"]-df.coef**2*df.energy
    df.to_csv(OUT/"screen.csv.gz",index=False)
    score=df.groupby(["role","probe"])[["oracle","transfer","native"]].mean()
    print(100*score[["oracle","transfer"]].div(score.native,axis=0),flush=True)

if __name__=="__main__":
    run()
