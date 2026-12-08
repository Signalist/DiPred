"""Select on calibration only. Archive the complete grid and all prespecified controls."""
import sys
from pathlib import Path

import pandas as pd
import torch
from reliability.backbone import configure
from .data import OUT, correction, panel, read, simple, write
from .spectral import Decoder, fit, fit_conv, moments, physical_mse

MODELS = OUT/"models"


def parameters(m):
    if m["kind"] == "conv":
        return m["kernel"].numel()
    g,c,t = m["w"].shape
    r = m["rank"]
    return g*(1 if m["kind"]=="blind" else 2)*(min(c*t,r*(c+t-r)) if r else c*t)


@torch.no_grad()
def screen(seed, first):
    spec = simple(seed)
    roles = ("fit","validation","calibration")
    stats = {}
    for role in roles:
        p = panel(role)
        stats[role] = moments(p,spec)
        print(seed,role,"moments",flush=True)
    MODELS.mkdir(exist_ok=True)
    rows = []
    def record(label,m):
        a = dict(label=label,seed=seed,parameters=parameters(m))
        a.update({k:v for k,v in m.items() if isinstance(v,(int,float,str))})
        for s in ("validation","calibration"):
            a[s] = physical_mse(stats[s],m)
        rows.append(a)
        return a["calibration"]
    if first:
        best = float("inf")
        for kind in ("directional","shell","individual"):
            for rank in (4,12,0):
                for lam in (.02,.2):
                    opts = dict(kind=kind,rank=rank,lam=lam)
                    mse = record("screen",fit(stats["fit"],**opts))
                    if mse < best:
                        best, choice = mse,opts
        write(OUT/"spectral-choice.json",choice)
    choice = read(OUT/"spectral-choice.json")
    controls = dict(spectral={},blind={"kind":"blind"},random={"kind":"random"},no_d={"view":"no_d"},
                    history={"view":"history"},base={"view":"base"},d_only={"view":"d_only"},bd={"view":"bd"},
                    rank4={"rank":4},energy4={"rank":4,"mode":"energy"},full={"rank":0})
    if choice["kind"] == "individual":
        # A permutation of singleton groups has the same prediction. Compare binned groups directly.
        controls["directional"]={"kind":"directional"}
    for label,changes in list(controls.items())+[("conv3",None)]:
        m = fit_conv(stats["fit"]) if changes is None else fit(stats["fit"],**{**choice,**changes})
        record(label,m)
        torch.save(m,MODELS/f"{label}-{seed}.pt")
        if label=="spectral":
            h,b,y,_ = p
            decoder = Decoder(m)
            score = []
            for x,z,t in zip(h.split(12),b.split(12),y.split(12)):
                d = correction(spec,x,z)
                score.extend((z+d+decoder(x,z,d)-t).square().mean((1,2,3,4)).tolist())
            direct = sum(score)/len(score)
            assert abs(direct-rows[-1]["calibration"]) < 2e-10,(direct,rows[-1])
    pd.DataFrame(rows).to_csv(OUT/f"spectral-screen-{seed}.csv",index=False)
    print(seed,choice,flush=True)


if __name__ == "__main__":
    configure()
    for s in map(int,sys.argv[1:]):
        screen(s,s==42)
