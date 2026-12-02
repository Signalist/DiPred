"""Fit bounded image displacements on measured velocities to screen expressibility only."""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes,ROOT,groups
from .full_residual_score import build
from .field_warp import warp
from wake_audit.evaluate import configure


WINDOWS=(20,80,160)
STEPS=60
MAX_SHIFT=2.


def masks(p):
    t,y,x=torch.meshgrid(*(torch.arange(n,device=p.device) for n in p.shape[-3:]),indexing="ij")
    fit=(t%2==0)&((x+y)%2==0)
    test=(t%2==1)&((x+y)%2==1)
    inside=(x>=2)&(x<62)&(y>=2)&(y<30)
    assert not (fit&test).any()
    return fit,test,test&inside


def screen_one(p,y,scale):
    n=p.shape[0]
    fit,test,inside=masks(p)
    result={}
    def per_case(v,mask):
        return (v-y).square()[:,:,mask].mean((1,2))
    base=per_case(p,test)
    base_in=per_case(p,inside)
    for mode in ("static_warp","moving_warp","additive","amplitude"):
        var=p.new_zeros(n,2,1 if mode=="static_warp" else 5,4,8).requires_grad_()
        opt=torch.optim.Adam([var],lr=.13)
        def apply():
            latent=var.tanh()
            dense=F.interpolate(latent,size=p.shape[-3:],mode="trilinear",align_corners=True)
            if mode.endswith("_warp"):
                v=warp(p,MAX_SHIFT*dense)
            elif mode=="additive":
                v=p+3*scale*dense
            else:
                v=p*(1+.3*dense)
            return v,dense
        best=per_case(p,fit).detach()
        best_var=torch.zeros_like(var)
        for step in range(STEPS+1):
            v,dense=apply()
            opt.zero_grad(set_to_none=True)
            # All methods see exactly the same even frames and checkerboard sites.
            measured=per_case(v,fit)
            with torch.no_grad():
                improved=measured<best
                best_var=torch.where(improved[:,None,None,None,None],var.detach(),best_var)
                best=torch.minimum(best,measured.detach())
            if step==STEPS:
                break
            loss=(measured/scale.flatten().square()).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            var.copy_(best_var)
            v,dense=apply()
            assert (per_case(v,fit)<=per_case(p,fit)+1e-8).all()
            zeros=torch.zeros_like(base)
            scores=dict(base=base,held_mse=per_case(v,test),base_inside=base_in,held_inside_mse=per_case(v,inside),
                        fit_mse=per_case(v,fit),fit_base=per_case(p,fit),shift_px=zeros,
                        symmetry_mse=base,reverse_mse=base,all_mse=(v-y).square().mean((1,2,3,4)),
                        all_base=(p-y).square().mean((1,2,3,4)))
            if mode.endswith("_warp"):
                minus=warp(p,-MAX_SHIFT*dense)
                scores.update(shift_px=MAX_SHIFT*dense.square().sum(1).mean((1,2,3)).sqrt(),
                              symmetry_mse=per_case((v+minus)*.5,test),reverse_mse=per_case(minus,test))
            result[mode]={k:v.cpu().tolist() for k,v in scores.items()}
    return result


def screen(role,arms):
    ds=Episodes("dipred","fit" if role=="source" else "dev")
    if role=="source":
        unique={}
        for row in sorted(ds.rows,key=lambda r:r["file"]):
            unique.setdefault(row["re"],row)
        rows=[dict(r,start=s) for r in unique.values() if r["frames"]>=220
              for s in sorted({0,min(400,r["frames"]-220)})]
    else:rows=ds.cases(200,"dev")
    for arm in arms:
        if role=="source" and arm in ("flat","corrected"):
            raise ValueError("source reference retrieval requires leave-group-out evaluation")
        net=build(arm)
        out=[]
        for batch in groups(rows,4):
            seq=ds.load(batch,200)
            x=seq[:,:,:20].contiguous()
            with torch.inference_mode():
                forecast=net(x,200)
            p=torch.cat([forecast[:,:,t:t+20] for t in WINDOWS]).clone()
            y=torch.cat([seq[:,:,20+t:40+t] for t in WINDOWS])
            scales=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(.005)
            scores=screen_one(p,y,scales.repeat(len(WINDOWS),1,1,1,1))
            keys=[(t,r) for t in WINDOWS for r in batch]
            for mode,values in scores.items():
                for i,(t,r) in enumerate(keys):
                    out.append(dict(role=role,arm=arm,mode=mode,file=r["file"],condition=r["re"],origin=r["start"],t=t,
                                    **{k:v[i] for k,v in values.items()}))
        d=pd.DataFrame(out)
        d.to_csv(ROOT/"results"/f"full_deformation_oracle_{role}_{arm}.csv.gz",index=False)
        g=d.groupby(["mode","condition","file"])[["base","held_mse","symmetry_mse"]].mean().groupby(["mode","condition"]).mean().groupby("mode").mean()
        print(role,arm,"held",((g.base-g.held_mse)*100/g.base).round(3).to_dict(),"direction",
              ((g.symmetry_mse-g.held_mse)*100/g.base).filter(like="_warp").round(3).to_dict(),flush=True)


def summarize():
    rows=[]
    numeric=["base","held_mse","base_inside","held_inside_mse","fit_base","fit_mse","all_base","all_mse",
             "symmetry_mse","reverse_mse","shift_px"]
    for path in sorted((ROOT/"results").glob("full_deformation_oracle_*.csv.gz")):
        d=pd.read_csv(path)
        keys=["role","arm","mode","condition","file"]
        grouped=d.groupby(keys)[numeric].mean().groupby(keys[:-1]).mean()
        assert not d.duplicated(keys+["origin","t"]).any()
        assert (d.fit_mse<=d.fit_base+1e-8).all() and set(d.t)==set(WINDOWS)
        for key,g in grouped.groupby(level=[0,1,2]):
            for re,v in [("equal_Re",g.mean()),*g.droplevel([0,1,2]).iterrows()]:
                rows.append(dict(role=key[0],arm=key[1],mode=key[2],condition=re,held_pct=100*(1-v.held_mse/v.base),
                                 inside_pct=100*(1-v.held_inside_mse/v.base_inside),fit_pct=100*(1-v.fit_mse/v.fit_base),
                                 direction_pct=100*(v.symmetry_mse-v.held_mse)/v.base if key[2].endswith("_warp") else None,
                                 **v.to_dict()))
    pd.DataFrame(rows).to_csv(ROOT/"results/full_deformation_oracle_summary.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--role",choices=("source","dev"),default="dev")
    ap.add_argument("--arms",nargs="+",default=["native","32-independent-direct-42"])
    ap.add_argument("--summary",action="store_true")
    a=ap.parse_args()
    configure("cuda")
    if a.summary:
        summarize()
    else:
        screen(a.role,a.arms)
