"""Screen whether disjoint source episodes share signed, time-resolved remaining errors."""
import collections

import pandas as pd
import torch
import torch.nn.functional as F

from .data import ROOT,Episodes,groups
from .full_residual import Forecast
from wake_audit.evaluate import configure


@torch.inference_mode()
def run():
    ds=Episodes("dipred","fit")
    # Both the prefix and target from one origin must be disjoint from the other.
    rows=[r for r in ds.rows if r["frames"]>=440]
    by_re=collections.Counter(r["re"] for r in rows)
    rows=[r for r in rows if by_re[r["re"]]>=2]
    cases=[dict(r,start=s) for r in rows for s in (0,min(400,r["frames"]-220))]
    m=Forecast(32,"temporal","direct",42,"decoder")
    measured={}
    for batch in groups(cases,4):
        seq=ds.load(batch,200)
        v=m(seq[:,:,:20].contiguous(),200)
        error=seq[:,:,40:]-v[:,:,20:]
        cells=F.avg_pool3d(error,(1,4,4),stride=(1,4,4)).reshape(len(batch),2,9,20,8,16)
        mse=error.square().mean((1,2,3,4))
        for i,r in enumerate(batch):
            measured[r["file"],r["start"]>0]=(cells[i].cpu().double(),float(mse[i]))
    out=[]
    for r in rows:
        ordered=sorted(a["file"] for a in rows if a["re"]==r["re"])
        different=ordered[(ordered.index(r["file"])+1)%len(ordered)]
        for late in (False,True):
            target,baseline=measured[r["file"],late]
            for pairing,donor in (("same_record",r["file"]),("other_record_same_Re",different)):
                source=measured[donor,not late][0]
                dc=source.mean(2,keepdim=True)
                dynamic=source-dc
                for component,v in (("window_mean",dc.expand_as(source)),("wave",dynamic),("wave_reversed",dynamic.flip(2))):
                    out.append(dict(file=r["file"],condition=r["re"],late=late,pairing=pairing,
                                    component=component,baseline=baseline,cross=float((target*v).mean()),
                                    power=float(v.square().mean())))
    d=pd.DataFrame(out)
    # The three Re are held out only from the scalar gain fit. The frozen
    # neural corrector already trained on all source records.
    held=set(sorted({r["re"] for r in ds.rows})[1::3])
    d["split"]=["held" if r in held else "fit" for r in d.condition]
    keys=["pairing","component"]
    f=d[d.split=="fit"].groupby(keys+["condition","file"])[["cross","power"]].mean().groupby(keys+["condition"]).mean().groupby(keys).mean()
    alpha=(f.cross/f.power.clip(lower=1e-18)).rename("source_gain")
    d=d.join(alpha,on=keys)
    d["benefit"]=2*d.source_gain*d.cross-d.source_gain**2*d.power
    d.to_csv(ROOT/"results/full_residual_origin_probe.csv.gz",index=False)
    held_table=d[d.split=="held"].groupby(keys+["condition","file"])[["baseline","benefit","source_gain"]].mean().groupby(keys+["condition"]).mean()
    macro=held_table.groupby(keys).mean()
    print("source fit/held",d.groupby("split").file.nunique().to_dict(),"held Re",sorted(d[d.split=="held"].condition.unique()),flush=True)
    print((100*macro.benefit/macro.baseline).round(5).to_string(),flush=True)


if __name__=="__main__":
    configure("cuda")
    run()
