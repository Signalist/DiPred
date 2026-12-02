"""Is the even, non-linear noise response informative on the original zero-start rollout?"""
import argparse

import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .decoder_error_state import perpendicular
from .inflow_observability import Observer
from .refinement_response import seeds_for
from wake_audit.evaluate import configure


class Counterfactual:
    """Offline paired draws via the original sampler and opposite initial signs."""
    def __init__(self,native):
        self.native=native
        self.sign=0

    def draw(self,h,seeds=None,capture=False):
        if capture:
            raise ValueError("unexpected hidden-state request")
        norm=(h-self.native.mean)/self.native.std
        if seeds is None:
            if self.sign:
                raise ValueError("paired seed missing")
            y=self.native.net.rollout(norm.contiguous(),sign=0)
        else:
            y=torch.cat([self.native.net.rollout(x[None].contiguous(),seed=int(seed),sign=self.sign)
                         for x,seed in zip(norm,seeds)])
        return y*self.native.std+self.native.mean,[]


def issued(model,h,t,rows,seed=None,sign=0):
    model.gain.path.strong.h=h
    model.gain.path.native.sign=sign
    p,f=model.gain.predict(t,seeds_for(rows,seed,t),"full")
    return model.gain.release(t,p,f,"speed_lead",model.w,"full")


def options(raw,p):
    pac=p-p.mean(2,keepdim=True)
    ac=raw-raw.mean(2,keepdim=True)
    direct=perpendicular(ac,pac)
    axes=(2,3,4)
    multiplier=(direct.square().sum(axes,keepdim=True)/pac.square().sum(axes,keepdim=True).clamp_min(1.e-20)).sqrt()
    return {"direction":direct,"all_ac":ac,"amplitude":-pac*multiplier}


@torch.inference_mode()
def probe(seed):
    data=Episodes("dipred","fit")
    model=Observer()
    model.gain.path.native=Counterfactual(model.gain.path.native.native)
    cases=data.cases(200,"fit",seed)
    rows=[r for file in sorted({r["file"] for r in cases})
          for r in [v for v in cases if v["file"]==file][::2]]
    held=set(sorted({r["re"] for r in rows})[1::3])
    out=[]
    for batch in groups(rows,4):
        seq=data.load(batch,200)
        model.gain.begin(seq[:,:,:20].contiguous(),200,"ordered",[r["group"] for r in batch])
        for t in range(0,200,20):
            h=model.gain.path.strong.h
            ref=issued(model,h,t,batch)
            if t not in (20,80,140):
                continue
            next_ref=issued(model,ref,t+20,batch)
            parts=[]
            for pair in range(2):
                key=35139+seed+pair*1131
                a,b=[issued(model,h,t,batch,key,sgn) for sgn in (1,-1)]
                # Child noise is fixed at zero. Both the even parent field and
                # curvature of the feedback map can contribute to its response.
                ca,cb=[issued(model,parent,t+20,batch) for parent in (a,b)]
                parts.append(((a+b)*.5-ref,(ca+cb)*.5-next_ref))
            model.gain.path.strong.h=ref
            for j,(stage,p,lead) in enumerate((("parent",ref,t),("child",next_ref,t+20))):
                opts=[options(v[j],p) for v in parts]
                e=seq[:,:,20+lead:40+lead]-p
                for mode in opts[0]:
                    a,b=[o[mode] for o in opts]
                    d=(a+b)*.5
                    axes=(1,2,3,4)
                    vals=torch.stack(((d*e).mean(axes),d.square().mean(axes),(a*b).mean(axes),
                                      .5*(a.square()+b.square()).mean(axes),e.square().mean(axes)),1).cpu().tolist()
                    for r,v in zip(batch,vals):
                        out.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=lead,stage=stage,
                                        held=r["re"] in held,mode=mode,**dict(zip(("align","energy","cross","pair_energy","mse"),v))))
    df=pd.DataFrame(out)
    df.to_csv(ROOT/"results"/f"even_response_source_s{seed}.csv.gz",index=False)
    keys=["stage","mode","held"]
    by_re=df.groupby(keys+["condition","file"])[["align","energy","cross","pair_energy","mse"]].mean().groupby(keys+["condition"]).mean()
    group=by_re.groupby(keys).mean()
    stats=[]
    for stage in ("parent","child"):
        for mode in ("direction","all_ac","amplitude"):
            fit=group.loc[stage,mode,False]
            gain=float((fit["align"]/fit["energy"]).clip(-1.5,1.5))
            for condition,row in [("equal_Re",group.loc[stage,mode,True]),*by_re.loc[stage,mode,True].iterrows()]:
                delta=2*gain*row["align"]-gain*gain*row["energy"]
                stats.append(dict(seed=seed,stage=stage,mode=mode,condition=condition,gain=gain,
                                  split_agreement=row["cross"]/row["pair_energy"],mse=row["mse"],direct=delta,
                                  pct=100*delta/row["mse"]))
    tab=pd.DataFrame(stats)
    tab.to_csv(ROOT/"results"/f"even_response_transfer_s{seed}.csv",index=False)
    print(tab[tab.condition=="equal_Re"].to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    configure("cuda")
    probe(args.seed)
