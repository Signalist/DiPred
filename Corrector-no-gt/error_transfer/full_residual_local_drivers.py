"""Intervene on the space and time support of early velocity errors for a fixed downstream late-wave target."""
import argparse
import itertools

import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .full_residual_motion_state import MotionState, path
from .full_residual_predictive_coordinates import TAG as COORDINATES
from .full_residual_smoother import Bank
from .full_residual_spatial_response import cosine_basis
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_local_drivers"
REGIONS = {"up":(0,11), "middle":(11,21), "down":(21,32)}
AREAS = [group for n in (1,2,3) for group in itertools.combinations(REGIONS,n)]
SEGMENTS = {"all":(0,10), "first_five":(0,5), "last_five":(5,10),
            "first_two":(0,2), "middle_two":(4,6), "last_two":(8,10)}
DEN = 2*20*16*32


class Target:
    def __init__(self):
        # A single target orientation is fixed for both independent fits.
        ck = torch.load(ROOT/"weights"/f"{COORDINATES}_s42.pt",map_location="cuda")
        self.t = cosine_basis(10,"cuda")[1:5]
        self.y = cosine_basis(16,"cuda")[:6]
        self.x = cosine_basis(32,"cuda")[:12]
        self.region_axes = {name:cosine_basis(b-a,"cuda")[:4] for name,(a,b) in REGIONS.items()}
        self.late_basis = torch.nn.functional.normalize(ck["release"][:4].double(),dim=1).T.contiguous()
        self.axes = {name:cosine_basis(b-a,"cuda")[1:5] for name,(a,b) in SEGMENTS.items()}

    def project(self,v):
        v=v.double()
        z=self.y@(v-v.mean(2,keepdim=True))@self.x.T
        return (torch.einsum("kt,bctyx->bckyx",self.t,z).flatten(1)@self.late_basis).float()

    def local(self,v):
        v=v.double()
        return torch.stack([(self.y@v[...,a:b]@self.region_axes[key].T).flatten(-2)
                            for key,(a,b) in REGIONS.items()],1)

    def segment(self,local,name):
        a,b=SEGMENTS[name]
        z=local[:,:,:,a:b]
        z=z-z.mean(3,keepdim=True)
        return torch.einsum("kt,brctf->brckf",self.axes[name],z).flatten(2).float()

    def design(self,h,p,b):
        return torch.cat([self.project(v) for v in (p[:,:,10:],b[:,:,10:],p[:,:,:10],b[:,:,:10],h[:,:,10:])],1)


def ridge(gram,cross):
    d=gram.diagonal().clamp_min(1e-24)
    # Relative to the average scale, avoid inverting near-null spatial edge features.
    return torch.linalg.solve(gram+(.08*d+.01*d.mean()).diag(),cross)


def load_motion(seed):
    model=MotionState("moving").cuda().eval()
    model.load_state_dict(torch.load(path("moving",seed),map_location="cuda")["model"])
    return model


def weights(bank,grid,seed):
    table=bank.fit[bank.fit.origin_seed==seed]
    idx=torch.tensor(table.index.values,device="cuda")
    unit=(bank.issued[idx,0]-bank.issued[idx,0].mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(.004**2)
    weight=torch.tensor(1/table.groupby("condition").file.transform("size").values,device="cuda")/unit
    moments={}
    for j in range(10):
        h,p,b=bank.issued[idx,j],bank.issued[idx,j+1],bank.raw[idx,j+1]
        err=bank.truth[idx,j+1]-p
        features=grid.local(err[:,:,:10])
        y=grid.project(err[:,:,10:])
        base=grid.design(h,p,b)
        x={"base":base}
        for segment in SEGMENTS:
            z=grid.segment(features,segment).flatten(1)
            x[segment,"signed"]=z
            x[segment,"magnitude"]=z.abs()
        for name,z in x.items():
            combined=torch.cat((z,y),1).double()
            stat=combined.T@(weight[:,None]*combined)
            key=(j==0,name)
            if key in moments:
                moments[key]+=stat
            else:
                moments[key]=stat
    result={}
    for (first,name),m in moments.items():
        if name=="base":
            result[first,"base"]=ridge(m[:-4,:-4],m[:-4,-4:]).float()
            continue
        segment,kind=name
        d=(len(m)-4)//3
        for region in AREAS:
            ids=torch.cat([torch.arange(i*d,(i+1)*d,device=m.device) for i,r in enumerate(REGIONS) if r in region])
            result[first,segment,region,kind]=ridge(m[ids][:,ids],m[ids,-4:]).float()
    return result


def collect(bank,grid,model,weight,seed):
    chunks=[]
    for role,table in (("cal",bank.new),("held",bank.held[bank.held.origin_seed==seed])):
        for _,part in table.groupby("file"):
            part=part.sort_values("origin")
            idx=torch.tensor(part.index.values,device="cuda")
            assert len(idx)==4 and part.origin.nunique()==4
            x=bank.issued[idx,0]
            for j in range(10):
                h,p,b,y=bank.issued[idx,j],bank.issued[idx,j+1],bank.raw[idx,j+1],bank.truth[idx,j+1]
                err=y-p
                late=grid.project(err[:,:,10:])
                ref=grid.design(h,p,b)@weight[j==0,"base"]
                early=p[:,:,:10]
                own=model(h,torch.zeros_like(idx))[0]-early
                initial=model(x,torch.full_like(idx,20*j))[0]-early
                near=model(bank.truth[idx,j],torch.zeros_like(idx))[0]-early
                actual=grid.local(err[:,:,:10])
                source={name:grid.local(v) for name,v in (("native",b[:,:,:10]-early),("initial",initial),
                                                            ("issued",own),("measured_history",near))}
                source["measured"]=actual
                source["wrong_origin"]=actual.roll(2,0)
                source["reversed"]=actual.flip((3,))
                source["magnitude"]=actual
                keys,fields=[],[]
                for segment in SEGMENTS:
                    for arm,local in source.items():
                        z=grid.segment(local,segment)
                        if arm=="magnitude":
                            z=z.abs()
                        for area in AREAS:
                            indices=[i for i,r in enumerate(REGIONS) if r in area]
                            state=z[:,indices].flatten(1)
                            pred=state@weight[j==0,segment,area,"magnitude" if arm=="magnitude" else "signed"]
                            keys.append((segment,"+".join(area),arm))
                            fields.append(pred)
                q=torch.stack(fields,1).double()
                y4=late.double()
                base=ref.double()
                stats=torch.stack(((q*(y4-base)[:,None]).sum(-1),q.square().sum(-1),
                                   (q*y4[:,None]).sum(-1)),2).cpu().numpy()/DEN
                bg=((2*base*y4-base.square()).sum(1)/DEN).tolist()
                keyframe=pd.DataFrame(keys,columns=["segment","area","arm"])
                for i,r in enumerate(part.itertuples()):
                    chunks.append(keyframe.assign(role=role,file=r.file,condition=r.condition,origin=r.origin,window=j+1,
                        dot=stats[i,:,0],power=stats[i,:,1],raw_dot=stats[i,:,2],baseline=bg[i],
                        mse=float(bank.mse[idx[i],j])))
    return pd.concat(chunks,ignore_index=True)


def summarize(d):
    keys=["segment","area","arm"]
    cal=d[d.role=="cal"].copy()
    cal["stage"]=cal.window.clip(upper=4)
    by=cal.groupby(keys+["stage","condition","file"])[["dot","power"]].mean().groupby(
        keys+["stage","condition"]).mean().groupby(keys+["stage"]).mean()
    alpha=(by["dot"]/(1.02*by.power).clip(lower=1e-24)).rename("alpha")
    d=d.assign(stage=d.window.clip(upper=4)).join(alpha,on=keys+["stage"])
    d["gain"]=2*d.alpha*d["dot"]-d.alpha**2*d.power
    out=[]
    for period,part in (("W1",d[d.window==1]),("21-200",d[d.window>=2]),("W2",d[d.window==2]),
                        ("W5",d[d.window==5]),("161-200",d[d.window>=9])):
        k=["role"]+keys
        vals=["dot","power","gain","mse","baseline"]
        re=part.groupby(k+["condition","file"])[vals].mean().groupby(k+["condition"]).mean()
        eq=re.groupby(k).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((re,eq)).reset_index()
        out.append(s.assign(period=period,increment_pct=100*s.gain/s.mse))
    return d,pd.concat(out,ignore_index=True),alpha


def audit(grid):
    x=torch.randn(2,2,10,16,32,device="cuda")
    base=grid.local(x)
    for name,(a,b) in SEGMENTS.items():
        perturbed=x.clone()
        perturbed[:,:,:a]+=13
        perturbed[:,:,b:]-=21
        assert torch.equal(grid.segment(base,name),grid.segment(grid.local(perturbed),name))
        bias=torch.randn_like(x[:,:,:1])
        assert float((grid.segment(grid.local(x+bias),name)-grid.segment(base,name)).abs().max())<3e-5
    delta=x.new_zeros(x.shape)
    delta[...,21:]=2*x[...,21:]
    assert torch.equal(grid.local(delta)[:,:2],torch.zeros_like(base[:,:2]))
    gram=grid.late_basis.T@grid.late_basis
    assert float((gram-torch.eye(4,device="cuda")).abs().max())<2e-6


@torch.inference_mode()
def main(seeds):
    grid=Target()
    audit(grid)
    bank=Bank()
    for seed in seeds:
        w=weights(bank,grid,seed)
        d,s,alpha=summarize(collect(bank,grid,load_motion(seed),w,seed))
        tag=f"{TAG}_s{seed}"
        d.to_csv(ROOT/"results"/(tag+"_records.csv.gz"),index=False)
        s.to_csv(ROOT/"results"/(tag+"_summary.csv"),index=False)
        atomic_save(dict(readouts={k:v.cpu() for k,v in w.items()},calibration=alpha.to_dict(),
                         late_basis=grid.late_basis.cpu(),source_cache_code=bank.code),ROOT/"weights"/(tag+".pt"))
        print(seed,s.query('role=="held" and condition=="equal_Re" and period=="21-200" and arm=="measured"').pivot(
              index="segment",columns="area",values="increment_pct").round(3).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    configure("cuda")
    main(args.seeds)
