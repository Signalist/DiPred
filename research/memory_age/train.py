"""Fit all ages without changing the number of issued training targets per epoch."""
import hashlib,time
import numpy as np
import pandas as pd
import torch
from .common import ARMS,HERE,OUT,delta,model,parent,path,register,variability
from research.window_transfer.train import path as parent_path


class Panel:
    def __init__(self,role):
        (self.h,self.b,self.y),self.ids,_,self.t=parent.stream(role)
        self.r=self.y-self.b
        self.k=torch.tensor([s//200 for _,_,s,_ in self.ids],device=self.t.device)
        self.idx=torch.arange(len(self.k),device=self.t.device)
        self.remaining={}
        for i,(name,_,s,_) in enumerate(self.ids):
            k=s//200
            assert self.ids[i-k][0]==name and self.ids[i-k][2]==0
        eligible=sorted(set(i-j for i,k in enumerate(self.k.tolist()) for j in range(1,k+1)))
        self.spread=np.concatenate([variability(self.r[ix]).cpu().numpy() for ix in np.array_split(eligible,12) if len(ix)])
    def target(self,seed):
        if seed not in self.remaining:
            self.remaining[seed]=self.y-(self.b+parent.frozen(self.h,self.b,seed))
        return self.remaining[seed]
    def args(self,idx,age):
        src=idx-age;v=age>0
        mask=v.reshape(-1,1,1,1,1,1)
        return (self.h[idx],self.b[idx],torch.where(mask,self.b[src],0),torch.where(mask,self.r[src],0),v,
                torch.stack([self.t[src],self.t[idx]],1))


@torch.no_grad()
def validate(net,arm,p,seed):
    residual=p.target(seed);scores=torch.zeros_like(p.t,dtype=torch.float64)
    for age in range(int(p.k.max())+1):
        eligible=p.idx[p.k==0] if age==0 else p.idx[p.k>=age]
        for idx in eligible.split(8):
            pred=delta(net,arm,*p.args(idx,torch.full_like(idx,age)))
            scores[idx]+=(residual[idx]-pred).double().square().mean((1,2,3,4,5))/p.k[idx].clamp_min(1)
    return float(pd.Series(scores.cpu().numpy()).groupby([r[0] for r in p.ids]).mean().mean())


def fit(arm,seed,tr,va):
    p=path(arm,seed);p.mkdir(exist_ok=True,parents=True)
    if (p/'fit.json').exists():return
    torch.manual_seed(seed);net=model(arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.0001)
    rng=np.random.default_rng(seed)
    k=tr.k.cpu().numpy();cycle=np.maximum(k,1)
    phase=np.random.default_rng(1000+seed).integers(0,cycle)
    residual=tr.target(seed);best=validate(net,arm,va,seed);selected=0
    curve=[dict(epoch=0,validation=best)]
    torch.save(net.state_dict(),p/'best.pt')
    for epoch in range(1,101):
        order=rng.permutation(len(k));assert len(np.unique(order))==len(k)
        ages=np.where(k,1+(phase+epoch-1)%cycle,0)
        tic=time.perf_counter();total=0
        for batch in torch.as_tensor(order,device=tr.t.device).split(16):
            source_age=torch.as_tensor(ages,device=tr.t.device)[batch]
            pred=delta(net,arm,*tr.args(batch,source_age))
            loss=((residual[batch]-pred)/.02).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            total+=float(loss.detach())*.02**2*len(batch)
        parent.sync();seconds=time.perf_counter()-tic
        score=validate(net,arm,va,seed);assert np.isfinite(score)
        curve.append(dict(epoch=epoch,validation=score,training=total/len(k),seconds=seconds,
                          schedule_hash=hashlib.sha256(np.stack((order,ages[order])).tobytes()).hexdigest(),
                          ages=np.bincount(ages).tolist(),lr=opt.param_groups[0]['lr']))
        if score<best:
            best=score;selected=epoch;torch.save(net.state_dict(),p/'best.pt')
        if epoch in (20,50):
            early=min(c['validation'] for c in curve if c['epoch']<=epoch-epoch//4)
            if best>=early*(1-.0025):break
            opt.param_groups[0]['lr']*=.4
    rec=dict(arm=arm,seed=seed,selected=selected,epochs=epoch,validation=best,params=sum(x.numel() for x in net.parameters()),
             train_targets=len(k),train_files=len({r[0] for r in tr.ids}),sha=parent.digest(p/'best.pt'),curve=curve)
    parent.save_json(p/'fit.json',rec);print(arm,seed,epoch,selected,best,flush=True)


def run():
    registration=parent.read_json(OUT/'registration.json')
    assert registration['protocol']==parent.digest(HERE/'protocol.json')
    tr,va=Panel('fit'),Panel('selection')
    for seed in parent.SEEDS:
        for arm in ARMS:fit(arm,seed,tr,va)
    weights={str((path(a,s)/'best.pt').relative_to(OUT)):parent.digest(path(a,s)/'best.pt') for a in ARMS for s in parent.SEEDS}
    ref={str((parent_path(a,s)/'best.pt').relative_to(parent.OUT)):parent.digest(parent_path(a,s)/'best.pt')
         for a in ('always','map','GF') for s in parent.SEEDS}
    c0={str(s):parent.digest(parent.data.OUT/'C'/'200'/'direct0'/str(s)/'best.pt') for s in parent.SEEDS}
    parent.save_json(OUT/'freeze.json',dict(registration=parent.digest(OUT/'registration.json'),weights=weights,
                  references=ref,c0=c0,fit_source_count=len(tr.spread),threshold=float(np.median(tr.spread))))
    print('frozen',flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':register()
    else:parent.setup();run()
