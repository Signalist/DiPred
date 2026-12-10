"""Issue the neural tangent candidate using observed velocity and one native trajectory."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from cadence_data import Context, Issue
from episode_data import Support
from flow import configure
from history_basis import XOnlyCenter
from kinematics_data import device, digest, physical
from latent_tangent_probe import STEPS, generator, jvp, unit
from noise_span_probe import bank, basis
from projected_phase import select, short_issues
from signed_transition import relative_steps
from state_data import UNIT, acquire, pack as state_pack, unpack
from tangent_readout import ARMS, HERE, OUT, TangentReadout, field_features, pack, usable


def primal(x):
    return torch.autograd.forward_ad.unpack_dual(x).primal


class TangentIssue:
    def __init__(self,arm,seed=42):
        device()
        self.arm=arm
        self.helper=Support()
        self.issue,self.context,self.history=Issue("strong"),Context(),XOnlyCenter()
        configure()
        self.native=self.issue.native
        self.denoises=0
        self.model=TangentReadout().cuda().eval()
        p=OUT/str(seed)/f"{arm}.pt"
        stamp=json.loads((OUT/str(seed)/"receipt.json").read_text())
        assert stamp["code"]==digest(HERE/"tangent_readout.py") and stamp["models"][arm]["weights"]==digest(p)
        self.model.load_state_dict(torch.load(p,map_location="cpu"))

    def tangent_trace(self,x,perturbation):
        pieces=[]
        calls=[]
        def observe(layer,args,pred):
            if not pieces:
                pieces.append(None)
                return
            v=primal(args[0])
            part=F.conv2d(v[:,:v.shape[1]//2],layer.weight[:,:v.shape[1]//2].contiguous(),padding=layer.padding)
            d=primal(pred)
            pieces.append((d.unflatten(1,(2,20)),(2*part-d).unflatten(1,(2,20))))
        backbone=self.native.net.net
        h=backbone.out.register_forward_hook(observe)
        k=backbone.register_forward_pre_hook(lambda _m,args:calls.append(int(args[1][0])))
        observation=(x-self.native.mean)/self.native.std
        try:
            b,j=jvp(self.native,observation,perturbation)
        finally:
            h.remove()
            k.remove()
        assert calls==list(STEPS) and len(pieces)==4
        f=[observation,(b-self.native.mean)/self.native.std,(x-x[:,:,-1:])/UNIT,(b-x[:,:,-1:])/UNIT]
        f.extend(v for p in pieces[1:] for v in p)
        self.denoises=4*len(x)
        return b,j,torch.cat([state_pack(y) for y in f],dim=-1)

    @torch.no_grad()
    def __call__(self,observed):
        x = observed[None] if observed.ndim==4 else observed
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        x=x.contiguous()
        e=short_issues(x,self.helper)
        if self.arm=="single_difference":
            b,trace,_,self.denoises=acquire(self.native,x)
            vector=relative_steps(b,x[:,:,-1:])
        else:
            if self.arm=="normal":
                perturbation=generator(x)
            else:
                block=e.unflatten(2,(3,4))
                short=(block-block.mean(3,keepdim=True)).flatten(2,3)
                perturbation=unit(torch.cat((short,short[:,:,4:]),dim=2))
            b,vector,trace=self.tangent_trace(x,perturbation)
            if self.arm=="shifted":
                vector=vector.unflatten(2,(4,5)).roll(2,dims=3).flatten(2,3)
        norm=self.issue.norm
        strong=b+UNIT*unpack(self.issue.direct((trace-norm["mean"])/norm["scale"])[0])
        _,refs=self.context(x,b,strong,benchmarks=True)
        c=refs["ordinary_logit"]
        h,*_=self.history(x)
        h=physical(h)
        common,_=basis(bank([b-c,h-c],5))
        f,scale=field_features(x,h,c,b,e)
        direction=usable(vector,common,scale)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            d,_,_=self.model(f,direction,scale)
        return c+d


@torch.no_grad()
def audit(seed):
    pool,index,_=select("development")
    result=[]
    for arm in ("conditioned","single_difference"):
        run=TangentIssue(arm,seed)
        for domain,g in index.groupby("domain"):
            ids=g.index.to_numpy()[:3]
            small={k:v[ids] for k,v in pool.items()}
            data,_=pack(small,index.iloc[ids],run.helper,run.native)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                v,_,_=run.model(data["f"],data[arm],data["scale"])
            reference=data["c"]+v
            live=run(small["x"])
            assert run.denoises==4*len(ids)
            actual=float((live-reference).abs().max())
            ratio=abs(float((live-small["y"]).square().mean()/(reference-small["y"]).square().mean())-1.)
            assert actual<.006 and ratio<.008,(arm,domain,actual,ratio)
            times=[]
            for step in range(4):
                torch.cuda.synchronize()
                now=time.monotonic()
                output=run(small["x"][:1])
                torch.cuda.synchronize()
                if step:
                    times.append((time.monotonic()-now)*1000)
                assert output.shape==(1,2,20,32,64) and run.denoises==4
            result.append(dict(arm=arm,domain=domain,windows=len(ids),native_denoises=4,
                               peak_velocity_drift=actual,relative_mse_drift=ratio,
                               median_a100_ms=float(np.median(times))))
    path=OUT/str(seed)
    f=pd.DataFrame(result)
    f.to_csv(path/"online.csv",index=False)
    log=dict(code=digest(Path(__file__)),real_cases=int(f.windows.sum()),native_steps=4,
             only_input="observed_twenty_frames",opened_confirmation=0)
    (path/"online.json").write_text(json.dumps(log,indent=2)+"\n")
    print("Verified tangent and deterministic neural entry points with the original four denoises.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    a=p.parse_args()
    if a.audit:
        audit(a.seed)
    elif a.arm is None or a.observed is None or a.forecast is None:
        p.error("provide arm and the observed and forecast arrays, or --audit")
    else:
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
        p=TangentIssue(a.arm,a.seed)(x)
        np.save(a.forecast,p.cpu().numpy())
