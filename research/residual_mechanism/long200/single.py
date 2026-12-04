"""Train on states actually visited by the 200-call stride-one forecaster."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from research.residual_20to20.data import digest
from research.structured_residual.core import Native
from research.simpleres_regression.model import delta
from ..common import base_model,configure,write_json
from .data import C,LONG,HERE,get
from .roll import collect


class SingleHead(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.ctx=nn.Sequential(nn.Conv2d(125,24,1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
                               nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU())
        self.out=nn.Conv2d(24,4 if kind=="single_anchor" else 2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def first(self,h0,h,b,f,age,mu,sd):
        drift=(h0.mean(2)-f[:,:,0])
        x=[((v-mu)/sd).flatten(1,2) for v in (h0,h,b)]
        age=age.view(-1,1,1,1).expand(-1,1,*h.shape[-2:])
        z=self.out(self.ctx(torch.cat([*x,drift/.02,(f[:,:,0]-b[:,:,0])/.02,age],1)))
        free=.02*z[:,:2]
        return free if self.kind=="single_direct" else free+z[:,2:].tanh()*drift

    def forward(self,h0,h,b,f,age,mu,sd,edit=None):
        d=self.first(h0,h,b,f,age,mu,sd)
        return d.unsqueeze(2).expand_as(f),torch.zeros_like(f)


def load_single(kind,seed):
    path=LONG/f"{kind}-{seed}.pt"
    assert digest(path)==json.loads((LONG/"single-lock.json").read_text())[path.name]
    m=SingleHead(kind).cuda().eval()
    m.load_state_dict(torch.load(path,map_location="cuda")["model"])
    return m


@torch.no_grad()
def acquire(h0,native,spec,model):
    m,k,mu,sd=spec
    states=[[] for _ in range(3)]
    offsets=range(0,200,4)
    for hstart in h0.split(16):
        h=hstart
        buf=[[] for _ in states]
        for t in range(200):
            b=native(h.contiguous())
            f=b+delta(m,k,h,b,mu,sd)
            age=h.new_full((len(h),),min(t/180,1.))
            p=f[:,:,0]+model.first(hstart,h,b,f,age,mu,sd)
            if t in offsets:
                for seq,field in zip(buf,(h,b,f[:,:,0:1])):
                    seq.append(field)
            h=torch.cat((h[:,:,1:],p.unsqueeze(2)),2)
        for seq,v in zip(states,buf):
            seq.append(torch.stack(v,1).flatten(0,1))
    return [torch.cat(x) for x in states]


def main():
    configure()
    native=Native()
    raw,val=get("fit"),get("selection")
    protocol=json.loads((HERE/"single-protocol.json").read_text())
    for seed in C["seeds"]:
        spec=base_model(seed)
        for kind in protocol["models"]:
            path=LONG/f"{kind}-{seed}.pt"
            trace=LONG/f"training-{kind}-{seed}.csv"
            if trace.exists(): continue
            torch.manual_seed(seed)
            model=SingleHead(kind).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            best=float("inf")
            record=[]
            for stage in range(4):
                with torch.no_grad():
                    p=collect(native,val[0].cuda(),spec,model,stride=1)[3]
                    mse=(p-val[2].cuda()).square().mean().item()
                record.append(dict(seed=seed,kind=kind,step=300*stage,validation=mse))
                if mse<best:
                    best=mse
                    torch.save(dict(model=model.state_dict(),step=300*stage),path)
                print(seed,kind,stage,mse,flush=True)
                if not np.isfinite(mse) or stage==3: break
                rng=np.random.default_rng(seed+173*stage)
                ids=8*np.arange(len(raw[0])//8)+rng.integers(8,size=len(raw[0])//8)
                h0=raw[0][ids].cuda()
                h,b,f=acquire(h0,native,spec,model)
                y=raw[2][ids].transpose(1,2).flatten(2,3)[:,:,::4].transpose(1,2).flatten(0,1).cuda()
                if not all(torch.isfinite(v).all() for v in (h,b,f)):
                    record[-1]["stop"]="nonfinite fit rollout"
                    break
                for g in opt.param_groups: g["lr"]=(.001,.0005,.00025)[stage]
                for draw in rng.integers(len(h),size=(300,32)):
                    ix=torch.as_tensor(draw,device="cuda")
                    age=((ix%50)*4/180).clamp(max=1)
                    change=model.first(h0[ix//50],h[ix],b[ix],f[ix],age,*spec[2:])
                    loss=((change+f[ix,:,0]-y[ix])/.02).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    opt.step()
                del h,b,f,y
            pd.DataFrame(record).to_csv(trace,index=False)
    write_json(LONG/"single-lock.json",{p.name:digest(p) for p in LONG.glob("single_*.pt")})


if __name__=="__main__": main()
