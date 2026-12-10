"""Fit local apparent transport only on observed velocity suffixes, with no Native calls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from fit_horizon_state import save_receipt,verify
from medium_matching import matched_ids,ordered_draws
from prepare_prefix_direction import common_observed
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"observed_motion"
CUTS=(4,6,8)
BUDGET=480


class Displacement(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(10,18,3,padding=1),nn.SiLU(),nn.Conv2d(18,16,3,padding=1),
                                    nn.SiLU(),nn.Conv2d(16,2,1))
        nn.init.zeros_(self.features[-1].weight)
        nn.init.zeros_(self.features[-1].bias)

    def forward(self,history):
        current=history[:,:,-1]
        prior=history[:,:,-2]
        earlier=history[:,:,-4]
        mean=history.mean(dim=2)
        time=history.diff(dim=2).square().mean(2).sqrt()
        x=(torch.cat((current,current-prior,current-earlier,current-mean,time),dim=1)/.10).asinh()
        return .85*self.features(x).tanh()


def single_grid(x):
    h,w=x.shape[-2:]
    a=torch.linspace(-1,1,w,device=x.device,dtype=x.dtype)
    b=torch.linspace(-1,1,h,device=x.device,dtype=x.dtype)
    row,col=torch.meshgrid(b,a,indexing="ij")
    return torch.stack((col,row),dim=-1)


def warp(field,flow,elapsed):
    """Transport coarse maps by elapsed multiples of the observed 0.04-s clock."""
    n,t=elapsed.shape
    h,w=field.shape[-2:]
    factor=field.new_tensor((2/(w-1),2/(h-1)))[None,:,None,None]
    v=(flow*factor).movedim(1,-1)
    grid=single_grid(field)[None,None]+elapsed[:,:,None,None,None]*v[:,None]
    fields=field.repeat_interleave(t,dim=0)
    values=F.grid_sample(fields,grid.flatten(0,1),mode="bilinear",padding_mode="border",align_corners=True)
    return values.unflatten(0,(n,t)).transpose(1,2)


def observed(x,rate):
    return F.avg_pool3d(common_observed(x,rate),(1,4,4))


def examples(net,x,cut):
    prefix=x[:,:,:cut]
    first=prefix[:,:,-1]
    elapsed=x.new_tensor((1,2))[None].expand(len(x),-1)
    drift=net(prefix)
    pred=warp(first,drift,elapsed)
    actual=x[:,:,cut:cut+2]
    return pred,actual,first.unsqueeze(2),drift


def load(folder):
    note=verify(folder)
    f=folder/"motion.pt"
    assert sha_file(f)==note["products"][f.name]
    net=Displacement().cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net


def fit(folder,x,batches,held,seed,identity):
    if (folder/"receipt.json").exists():
        note=verify(folder)
        assert note["definition"]==identity
        return
    torch.manual_seed(seed)
    net=Displacement().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    cuts=np.tile(CUTS,BUDGET//3)
    np.random.default_rng(seed).shuffle(cuts)
    log,validation=[],[]
    for step,(ids,cut) in enumerate(zip(batches,cuts),1):
        q,t,p,v=examples(net,x[ids],int(cut))
        mse=(q-t).square().mean()
        rough=v.diff(dim=2).square().mean()+v.diff(dim=3).square().mean()
        objective=mse/.01+.015*rough
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        bound=nn.utils.clip_grad_norm_(net.parameters(),1.)
        grad=net.features[0].weight.grad.norm()
        if step==1:
            torch.testing.assert_close(q,p.expand_as(q),atol=2e-6,rtol=0)
            assert net.features[-1].weight.grad.norm()>0
        if step==2:
            assert grad>0
        optimizer.step()
        log.append([step,int(cut),mse.item(),(p-t).square().mean().item(),v.square().mean().item(),bound.item(),grad.item()])
        if step in (120,240,480):
            with torch.no_grad():
                for field,meta in held:
                    for c in CUTS:
                        pred,desired,aug,_=examples(net,field,c)
                        risk=(pred-desired).square().mean((1,3,4)).cpu().numpy()
                        reference=(aug-desired).square().mean((1,3,4)).cpu().numpy()
                        validation.append(meta.assign(step=step,cut=c,mse_lead1=risk[:,0],mse_lead2=risk[:,1],
                                                      persistence1=reference[:,0],persistence2=reference[:,1]))
    assert np.isfinite(log).all()
    columns=["step","cut","mse","persistence","motion_energy","gradient","encoder_gradient"]
    pd.DataFrame(log,columns=columns).to_csv(folder/"train.csv",index=False)
    pd.concat(validation).to_csv(folder/"held_observed.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    write(folder/"order.json",dict(batches=batches,cuts=cuts.tolist()))
    torch.save(net.state_dict(),folder/"motion.pt")
    save_receipt(folder,"receipt.json",definition=identity,updates=len(batches),target="observed suffix only",
                 parameters=sum(w.numel() for w in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run(seed):
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    out=OUT/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    responses={}
    for f,g in enumerate(FOLDS):
        a,b,targets,matching,*_=data.fold(f)
        n=len(a.data["rows"])
        members=matched_ids(matching,n)
        ma=members["measured"]
        nu=[i-n for i in members["numerical"]]
        scope=(a,b)
        x=[]
        for p,ids in ((a,ma),(b,nu)):
            assert set(p.data["rows"].iloc[ids].group).isdisjoint(g)
            velocity=p.data["x"][ids]
            times=velocity.new_tensor(p.data["rows"].rate.to_numpy())[ids]
            x.append(observed(velocity,times))
        joint=torch.cat(x)
        local={v:i for i,v in enumerate(members["mixed"])}
        pairs=ordered_draws(matching,n,BUDGET,seed+f)["mixed"]
        indexed=sorted({(local[row[j]],local[row[j+1]]) for row in pairs for j in range(0,len(row),2)})
        i,j=zip(*indexed)
        assert torch.equal(joint[list(i)],joint[list(j)])
        orders=[[local[i0] for i0 in b[::2]] for b in pairs]
        met=[]
        for p in targets:
            actual=p.data["x"]
            meta=p.data["rows"][["file","group","rate","boundary"]].assign(scope=p.scope)
            met.append((observed(actual,actual.new_tensor(meta.rate.to_numpy())),meta))
        path=out/str(f)
        path.mkdir(exist_ok=True)
        definition=dict(code=sha_file(__file__),seed=seed,fold=f,excluded_groups=list(g),source=data.provenance,
                        target="observed suffix",common_dt_s=.04,cutoffs=list(CUTS),support_leads=[1,2])
        p=path/"definition.json"
        if not p.exists():
            write(p,definition)
        assert read_json(p)==definition
        fit(path,joint,orders,met,seed,sha_file(p))
        responses[str(f)]=sha_file(path/"receipt.json")
        print("observed-only local warp",seed,f,flush=True)
    save_receipt(out,"receipt.json",folds=responses,updates=len(FOLDS)*BUDGET,
                 native_reads=0,new_confirmation_opened=0)


if __name__=="__main__":
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args=opts.parse_args()
    configure()
    run(args.seed)
