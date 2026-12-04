"""Optimize the issued 200 frames through ten frozen native calls, including history gradients."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from research.structured_residual.core import Native
from research.simpleres_regression.model import delta
from research.residual_20to20.data import digest
from ..common import base_model,configure,write_json
from .data import C,LONG,HERE,get
from .roll import collect


class TrajectoryHead(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.pool=nn.Parameter(torch.zeros(1,2,20,1,1))
        self.features=nn.Sequential(nn.Conv2d(7,12,1),nn.SiLU(),nn.Conv2d(12,12,1),nn.SiLU())
        self.out=nn.Conv2d(12,2 if kind in ("trajectory_direct","trajectory_no_initial") else 4,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,h0,h,b,f,age,mu,sd,edit=None):
        w=self.pool.softmax(2)
        initial=(h0*w).sum(2)-f.mean(2)
        recent=(h*w).sum(2)-f.mean(2)
        if self.kind=="trajectory_no_initial" or edit=="mask_initial": initial=recent
        age=age.view(-1,1,1,1).expand(-1,1,*h.shape[-2:])
        x=torch.cat([initial/.02,recent/.02,(f-b).mean(2)/.02,age],1)
        z=self.out(self.features(x))
        free=(.02*z[:,:2]).unsqueeze(2).expand_as(f)
        if self.kind in ("trajectory_direct","trajectory_no_initial") or edit=="no_operator":
            return free,torch.zeros_like(f)
        direction=recent if self.kind=="trajectory_recent" or edit=="replace" else initial
        return free,(z[:,2:]*direction).unsqueeze(2).expand_as(f)


def load_trajectory(kind,seed):
    p=LONG/f"{kind}-{seed}.pt"
    lock="trajectory-detach-lock.json" if kind.endswith("_detach") else "trajectory-lock.json"
    if kind=="trajectory_no_initial": lock="trajectory-input-lock.json"
    assert digest(p)==json.loads((LONG/lock).read_text())[p.name]
    m=TrajectoryHead(kind.replace("_detach","")).cuda().eval()
    m.load_state_dict(torch.load(p,map_location="cuda")["model"])
    return m


def main(detached=False,no_initial=False):
    configure()
    proto=json.loads((HERE/"trajectory-protocol.json").read_text())
    hseries,_,truth,_=get("fit")
    v=get("selection")
    native=Native()
    for seed in C["seeds"]:
        spec=base_model(seed)
        m,k,mu,sd=spec
        m.eval().requires_grad_(False)
        def native_step(h):
            b=native.predictor.sample((h-native.mean)/native.std)*native.std+native.mean
            return b,b+delta(m,k,h,b,mu,sd)
        with torch.no_grad():
            h=hseries[:2].cuda()
            b0=native(h)
            b,f=native_step(h)
            torch.testing.assert_close(b,b0,atol=0,rtol=0)
        arms=["trajectory_no_initial"] if no_initial else proto["arms"][:2] if detached else proto["arms"]
        for design in arms:
            kind=design+"_detach" if detached else design
            trace=LONG/f"training-{kind}-{seed}.csv"
            if trace.exists(): continue
            torch.manual_seed(seed)
            net=TrajectoryHead(design).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=proto["lr"],weight_decay=.0001)
            rng=np.random.default_rng(seed+361)
            logs=[]
            best=float("inf")
            for step in range(65):
                if step in (0,16,32,64):
                    with torch.no_grad():
                        p=collect(native,v[0].cuda(),spec,net)[3]
                        score=(p-v[2].cuda()).square().mean().item()
                    logs.append(dict(step=step,seed=seed,kind=kind,validation=score))
                    if score<best:
                        best=score
                        torch.save(dict(step=step,model=net.state_dict()),LONG/f"{kind}-{seed}.pt")
                    print(kind,seed,step,score,flush=True)
                if step==64: break
                ix=rng.choice(len(hseries),4,replace=False)
                h0=hseries[ix].cuda()
                h=h0
                issued=[]
                for j in range(10):
                    b,f=checkpoint(native_step,h) if h.requires_grad else native_step(h)
                    d,a=net(h0,h,b,f,h.new_full((len(h),),j/9),mu,sd)
                    h=f+d+a
                    issued.append(h)
                    if detached: h=h.detach()
                loss=((torch.stack(issued,1)-truth[ix].cuda())/.02).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
            pd.DataFrame(logs).to_csv(trace,index=False)
    names=[f"{arm}{'_detach' if detached else ''}-{seed}.pt" for arm in arms for seed in C["seeds"]]
    lock="trajectory-detach-lock.json" if detached else "trajectory-lock.json"
    if no_initial: lock="trajectory-input-lock.json"
    write_json(LONG/lock,{name:digest(LONG/name) for name in names})


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--detach",action="store_true")
    parser.add_argument("--no-initial",action="store_true")
    args=parser.parse_args()
    main(args.detach,args.no_initial)
