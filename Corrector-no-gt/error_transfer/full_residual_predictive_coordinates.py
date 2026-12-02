"""Estimate the signed early-window coordinates that explain subsequent temporal fluctuations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import sha
from .data import ROOT
from .full_residual_smoother import Bank
from .full_residual_smoother_scores import calibrated
from .full_residual_spatial_response import cosine_basis
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_predictive_coordinates"
RANKS = (1,4,16,64)


class CoordinateSystem:
    def __init__(self, bank, seed):
        self.t = cosine_basis(10,"cuda")[1:5].float()
        self.y = cosine_basis(16,"cuda")[:6].float()
        self.x = cosine_basis(32,"cuda")[:12].float()
        self.unit = (bank.issued[:,0]-bank.issued[:,0].mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(.004**2).sqrt()
        # Each seed fits a separate operator from four origins/file; calibration uses a third set.
        fit = bank.fit[bank.fit.origin_seed==seed]
        self.tr, self.held, self.cal = fit, bank.held[bank.held.origin_seed==seed], bank.new
        xs,ys,weights = [],[],[]
        freq = fit.groupby("condition").file.transform("size")
        for j in range(1,10):
            idx = torch.tensor(fit.index.values,device="cuda")
            err = bank.truth[idx,j+1]-bank.issued[idx,j+1]
            unit = self.unit[idx,None]
            xs.append(self.encode(err[:,:,:10])/unit)
            ys.append(self.encode(err[:,:,10:])/unit)
            weights.extend(1/freq.values)
        x,y = torch.cat(xs).double(),torch.cat(ys).double()
        w = torch.tensor(np.array(weights),device="cuda")
        w = w/w.sum()
        xx = x.T@(w[:,None]*x)
        xy = x.T@(w[:,None]*y)
        eig,v = torch.linalg.eigh(xx)
        floor = .07*xx.diagonal().mean()
        inv = (v*(eig.clamp_min(0)+floor).rsqrt())@v.T
        u,s,vh = torch.linalg.svd(inv@xy,full_matrices=False)
        self.extract = (inv@u[:,:64]).float()
        self.release = (s[:64,None]*vh[:64]).float()
        self.typical = (w[:,None]*(x@self.extract.double()).abs()).sum(0).float()
        self.signed_mean = (w[:,None]*(x@self.extract.double()).sign()).sum(0).float()
        self.sign_scale = self.release.square().sum(1).sqrt()
        self.sign_scale /= self.sign_scale.mean()

    def encode(self,v):
        spatial = self.y@v@self.x.T
        return torch.einsum("kt,bctyx->bckyx",self.t,spatial-spatial.mean(2,keepdim=True)).flatten(1)

    def amplitudes(self,v,unit):
        return (self.encode(v)/unit[:,None])@self.extract

    def project(self,a,unit,k):
        return (a[:,:k]@self.release[:k])*unit[:,None]


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(4*2*10+5,48,3,padding=1),nn.GroupNorm(6,48),nn.SiLU(),
                                    nn.Conv2d(48,48,3,padding=1,stride=2),nn.GroupNorm(6,48),nn.SiLU(),
                                    nn.Conv2d(48,48,3,padding=1,stride=2),nn.GroupNorm(6,48),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(48*2*4,128),nn.SiLU(),nn.Linear(128,64))
        nn.init.normal_(self.head[-1].weight,std=.002)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,h,p,b,j,unit,permutation=None):
        mu = x.mean(2,keepdim=True)
        speed = x.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        features=[]
        for v in (x,h,p,b):
            if permutation is not None:
                v = v.gather(2,permutation[:,None,:,None,None].expand_as(v))
            a = ((v-mu)/unit[:,None,None,None,None]).unflatten(2,(10,2)).mean(3)
            features.append(a.flatten(1,2))
        one = torch.ones_like(x[:,0,:1])
        yy = torch.linspace(-1,1,x.size(-2),device=x.device)[None,None,:,None]
        xx = torch.linspace(-1,1,x.size(-1),device=x.device)[None,None,None,:]
        z = self.layers(torch.cat(features+[mu[:,:,0]/speed[:,:,0],one*yy,one*xx,one*(j/(j+2))[:,None,None,None]],1))
        return self.head(F.avg_pool2d(z,2).flatten(1))


def weight_path(seed,view):
    return ROOT/"weights"/f"{TAG}_{view}_{seed}.pt"


def train(bank,cs,seed,view,steps=900):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model=Observer().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006)
    cfg=dict(seed=seed,view=view,steps=steps,code_sha=sha(Path(__file__)),source_cache_code=bank.code)
    dest=weight_path(seed,view)
    resume=dest.with_name(dest.stem+"_resume.pt")
    start,curve=0,[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==cfg
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["schedule"])
        rng.bit_generator.state=ck["numpy"]
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state_all(ck["cuda"])
        start,curve=ck["step"],ck["curve"]
    prob=1/bank.fit.groupby("condition").file.transform("size").values
    prob=prob/prob.sum()
    for step in range(start+1,steps+1):
        idx=torch.tensor(rng.choice(bank.fit.index,28,p=prob),device="cuda")
        j=torch.tensor(rng.integers(1,10,len(idx)),device="cuda")
        perm=torch.tensor(rng.random((len(idx),20)).argsort(1),device="cuda")
        unit=cs.unit[idx]
        target=cs.amplitudes(bank.truth[idx,j+1,:,:10],unit)
        estimate=model(bank.issued[idx,0],bank.issued[idx,j],bank.issued[idx,j+1],bank.raw[idx,j+1],j,unit,
                       perm if view=="shuffled" else None)
        loss=((estimate-target).square()*cs.sign_scale).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.))
        if not np.isfinite(grad):
            raise FloatingPointError(step)
        opt.step()
        sched.step()
        curve.append((step,float(loss.detach()),grad))
        if step%300==0 or step==steps:
            atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),
                             step=step,curve=curve,numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),
                             cuda=torch.cuda.get_rng_state_all()),resume)
    atomic_save(dict(config=cfg,model=model.state_dict()),dest)
    pd.DataFrame(curve,columns=["step","loss","gradient"]).to_csv(ROOT/"results"/(dest.stem+"_curve.csv"),index=False)
    return model.eval()


@torch.inference_mode()
def score(bank,cs,seed,nets):
    raw=[]
    for role,table in (("fit",cs.cal),("held",cs.held)):
        for _,part in table.groupby("file"):
            ids=part.sort_values("origin").index
            idx=torch.tensor(ids.values,device="cuda")
            assert len(idx)==4
            x=bank.issued[idx,0]
            unit=cs.unit[idx]
            for window in range(2,11):
                j=torch.full_like(idx,window-1)
                h,p,b,y=bank.issued[idx,window-1],bank.issued[idx,window],bank.raw[idx,window],bank.truth[idx,window]
                true=cs.amplitudes(y[:,:,:10]-p[:,:,:10],unit)
                published=cs.amplitudes(p[:,:,:10],unit)
                residual=y[:,:,10:]-p[:,:,10:]
                target=cs.encode(residual)
                means=cs.amplitudes(y[:,:,:10],unit)
                amplitudes=dict(measured=true,sign_only=true.sign()*cs.typical,
                                unsigned=true.abs()*cs.signed_mean,wrong_origin=true.roll(2,0),
                                reversed_early=cs.amplitudes((y[:,:,:10]-p[:,:,:10]).flip(2),unit),
                                native=cs.amplitudes(b[:,:,:10]-p[:,:,:10],unit))
                perm=np.stack([np.random.default_rng(seed+int(i)*101+window).permutation(20) for i in ids])
                for view,net in nets.items():
                    q=net(x,h,p,b,j,unit,torch.tensor(perm,device="cuda") if view=="shuffled" else None)
                    amplitudes[view]=q-published
                for rank in RANKS:
                    base=[cs.encode(p[:,:,10:]),cs.encode(b[:,:,10:]),cs.project(-published,unit,rank)]
                    for arm,a in amplitudes.items():
                        delta=cs.project(a,unit,rank)
                        z=torch.stack(base+[delta,target],1).double()
                        gram=(z@z.mT)/(2*20*16*32)
                        power=cs.sign_scale[:rank].square()
                        accuracy=((a[:,:rank]*true[:,:rank]>0)*power).sum(1)/power.sum()
                        inferred=a[:,:rank]+published[:,:rank]
                        physical_skill=((2*inferred*means[:,:rank]-inferred.square())*power).sum(1)
                        ref=(means[:,:rank].square()*power).sum(1)
                        for info,m,sg,sk,pw,err in zip(part.loc[ids].itertuples(),gram.cpu().numpy(),accuracy.tolist(),
                                                        physical_skill.tolist(),ref.tolist(),bank.mse[idx,window-1].tolist()):
                            r=dict(role=role,condition=info.condition,file=info.file,origin=info.origin,
                                   window=window,rank=rank,arm=arm,mse=err,sign_agreement=sg,physical_gain=sk,physical_ref=pw)
                            r.update({f"g{i}{k}":m[i,k] for i in range(5) for k in range(i,5)})
                            raw.append(r)
    d=pd.DataFrame(raw)
    records=[];weights={}
    for (rank,arm,stage),part in d.groupby(["rank","arm",d.window.clip(upper=4)]):
        g=np.empty((len(part),5,5))
        for i in range(5):
            for k in range(i,5):
                g[:,i,k]=g[:,k,i]=part[f"g{i}{k}"]
        train=part[part.role=="fit"]
        wt=1/(train.groupby("condition").file.transform("nunique")*train.groupby("file").file.transform("size"))
        m=np.average(g[part.role=="fit"],axis=0,weights=wt)
        before,after=calibrated(m)
        def benefit(w):
            return 2*g[:,:-1,-1]@w-np.einsum("i,nij,j->n",w,g[:,:-1,:-1],w)
        weights[rank,arm,stage]=(before,after)
        records.append(part.assign(increment=benefit(after)-benefit(before),gain=benefit(after)))
    made=pd.concat(records,ignore_index=True)
    keys=["role","rank","arm"]
    vals=["mse","increment","gain","sign_agreement","physical_gain","physical_ref"]
    summaries=[]
    for period,sub in (("21-200",made),("W2",made[made.window==2]),("W5",made[made.window==5]),("161-200",made[made.window>=9])):
        re=sub.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
        eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((re,eq)).reset_index()
        summaries.append(s.assign(period=period,increment_pct=100*s.increment/s.mse,
                                  physical_skill_pct=100*s.physical_gain/s.physical_ref))
    return made,pd.concat(summaries,ignore_index=True),weights


def main(seeds):
    bank=Bank()
    for seed in seeds:
        cs=CoordinateSystem(bank,seed)
        nets={name:train(bank,cs,seed,name) for name in ("ordered","shuffled")}
        d,s,w=score(bank,cs,seed,nets)
        tag=f"{TAG}_s{seed}"
        d.to_csv(ROOT/"results"/(tag+"_records.csv.gz"),index=False)
        s.to_csv(ROOT/"results"/(tag+"_summary.csv"),index=False)
        atomic_save(dict(extract=cs.extract.cpu(),release=cs.release.cpu(),typical=cs.typical.cpu(),
                         signed_mean=cs.signed_mean.cpu(),readouts=w),ROOT/"weights"/(tag+".pt"))
        print(seed,s.query('role=="held" and condition=="equal_Re" and period=="21-200"').pivot(
              index="arm",columns="rank",values="increment_pct").round(3).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    configure("cuda")
    main(args.seeds)
