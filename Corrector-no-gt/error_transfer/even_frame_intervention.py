"""Resolve propagated pair means and the role of cross-physical-frame covariance."""
import argparse

import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .even_response_probe import Counterfactual, issued, options
from .inflow_observability import Observer
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure


def signs(batch,t,seed):
    output=[]
    for r in batch:
        g=torch.Generator().manual_seed(sample_seed(seed,r["file"],r["start"],t))
        output.append(2*torch.randint(0,2,(20,),generator=g)-1)
    return torch.stack(output).cuda()[:,None,:,None,None]


@torch.inference_mode()
def experiment(seed):
    ds=Episodes("dipred","fit")
    model=Observer()
    model.gain.path.native=Counterfactual(model.gain.path.native.native)
    cases=ds.cases(200,"fit",seed)
    rows=[r for f in sorted({r["file"] for r in cases}) for r in [v for v in cases if v["file"]==f][::2]]
    reserved=set(sorted({r["re"] for r in rows})[1::3])
    out=[]
    for batch in groups(rows,4):
        seq=ds.load(batch,200)
        model.gain.begin(seq[:,:,:20].contiguous(),200,"ordered",[r["group"] for r in batch])
        for t in range(0,200,20):
            h=model.gain.path.strong.h
            p=issued(model,h,t,batch)
            if t not in (20,80,140):
                continue
            c=issued(model,p,t+20,batch)
            pairs=[]
            for j in range(2):
                key=35139+seed+j*1131
                a,b=[issued(model,h,t,batch,key,k) for k in (1,-1)]
                mean=(a+b)*.5
                dev=(a-b)*.5
                flips=signs(batch,t,95113+seed+j*511)
                plus,minus=mean+dev*flips,mean-dev*flips
                cm=issued(model,mean,t+20,batch)
                ca,cb,cu,cv=[issued(model,v,t+20,batch) for v in (a,b,plus,minus)]
                correct=(ca+cb)*.5
                shuffled=(cu+cv)*.5
                pairs.append(dict(full=correct-c,mean=cm-c,curvature=correct-cm,
                                  marginals=shuffled-c,frame_relation=correct-shuffled))
            model.gain.path.strong.h=p
            e=seq[:,:,t+40:t+60]-c
            for arm in pairs[0]:
                a,b=[options(k[arm],c)["direction"] for k in pairs]
                v=(a+b)*.5
                axes=(1,2,3,4)
                vals=torch.stack(((v*e).mean(axes),v.square().mean(axes),(a*b).mean(axes),
                                  .5*(a.square()+b.square()).mean(axes),e.square().mean(axes)),1).cpu().tolist()
                for r,w in zip(batch,vals):
                    out.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t+20,arm=arm,
                                    held=r["re"] in reserved,**dict(zip(("align","energy","cross","pair_energy","mse"),w))))
    df=pd.DataFrame(out)
    df.to_csv(ROOT/"results"/f"even_frame_intervention_s{seed}.csv.gz",index=False)
    cond=df.groupby(["arm","held","condition","file"])[["align","energy","cross","pair_energy","mse"]].mean().groupby(["arm","held","condition"]).mean()
    agg=cond.groupby(["arm","held"]).mean()
    rows=[]
    for arm in df.arm.unique():
        src=agg.loc[(arm,False)]
        gain=float((src["align"]/src["energy"]).clip(-1.5,1.5))
        for condition,v in [("equal_Re",agg.loc[arm,True]),*cond.loc[arm,True].iterrows()]:
            direct=2*gain*v["align"]-gain*gain*v["energy"]
            rows.append(dict(arm=arm,condition=condition,gain=gain,direct=direct,pct=100*direct/v["mse"],
                             split_agreement=v["cross"]/v["pair_energy"],energy=v["energy"]))
    tab=pd.DataFrame(rows)
    tab.to_csv(ROOT/"results"/f"even_frame_effect_s{seed}.csv",index=False)
    print(seed,tab[tab.condition=="equal_Re"].to_string(index=False),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",default=42,type=int)
    args=ap.parse_args()
    configure("cuda")
    experiment(args.seed)
