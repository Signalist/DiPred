"""Full-trajectory held selection, complete issue epochs and the validation branch gates."""
import hashlib,time,sys
import numpy as np
import pandas as pd
import torch
from .common import *
from .model import *


class Panel:
    def __init__(self,role):
        (self.h,self.b,self.y),self.ids,self.prev,self.t=stream(role)
        self.args=w.inputs(self.h,self.b,self.y,self.prev,self.t)
        self.k=torch.as_tensor([r[2]//200 for r in self.ids],device=w.DEVICE)
        self.r=self.y-self.b
        self.maps=mean(self.r)
        self.ref={};self.base={}
        self.refnet={}
        self.public=None
    def subset(self,i):
        return tuple(v[i] for v in self.args)
    def bank(self,i):
        lags=torch.arange(1,4,device=w.DEVICE)[None]
        valid=lags<=self.k[i,None];src=(i[:,None]-lags).clamp_min(0)
        mask=valid.reshape(len(i),3,1,1,1,1,1)
        bs=torch.where(mask,self.b[src],0.)
        ms=torch.where(mask,self.maps[src],0.)
        ts=torch.where(valid,self.t[src],self.t[i,None])
        return bs,ms,ts,valid
    @torch.no_grad()
    def prep(self,seed):
        self.refnet[seed]=chosen('map',seed).requires_grad_(False)
        self.base[seed]=self.b+w.frozen(self.h,self.b,seed)
        self.ref[seed]=self.base[seed]+torch.cat([predict_increment(self.refnet[seed],*self.subset(slice(i,i+1))) for i in range(len(self.b))])
    def summary(self,v):
        return float(pd.Series(v.detach().cpu().numpy()).groupby([r[0] for r in self.ids]).mean().mean())


def public_pair(fit,target):
    """File-excluded common fit pair at each source ordinal; release the pooled tensor."""
    cache={};bs=[];rs=[]
    for i,(name,_,start,_) in enumerate(target.ids):
        k=start//200;key=(name if target is fit else None,k)
        if key not in cache:
            ix=[j for j,r in enumerate(fit.ids) if r[2]//200==k-1 and r[0]!=name and fit.k[j]<3]
            if not k:pair=(torch.zeros_like(fit.b[0]),torch.zeros_like(fit.maps[0]))
            else:pair=(fit.b[ix].mean(0),fit.maps[ix].mean(0))
            cache[key]=pair
        a,b=cache[key];bs.append(a);rs.append(b)
    target.public=(torch.stack(bs),torch.stack(rs))


def location(arm,seed):
    return OUT/'fits'/arm/str(seed)


def new(arm):
    return (Pool() if arm=='pool' else Reader(arm)).to(w.DEVICE)


def restore(arm,seed):
    loc=location(arm,seed);r=w.read_json(loc/'fit.json')
    assert r['sha']==w.digest(loc/'best.pt')
    net=new(arm);net.load_state_dict(torch.load(loc/'best.pt',map_location=w.DEVICE))
    return net.eval()


def prediction(arm,net,p,idx,seed):
    args=p.subset(idx)
    if arm=='pool':return p.base[seed][idx]+pooled(net,p.refnet[seed],args,p.bank(idx))[0]
    if arm=='publicFit':
        h,b,_,_,v,t=args
        args=h,b,p.public[0][idx],p.public[1][idx].expand_as(b),v,t
    base=p.ref[seed] if arm in ABOVE else p.base[seed]
    return base[idx]+correction(net,args)


@torch.no_grad()
def validate(arm,net,p,seed):
    err=[]
    for idx in torch.arange(len(p.b),device=w.DEVICE).split(8):
        e=(p.y[idx]-prediction(arm,net,p,idx,seed)).double()
        err.append(torch.stack([z.square().mean((1,2,3,4,5)) for z in (e,e-mean(e),mean(e))],1))
    a=torch.cat(err)
    return [p.summary(v) for v in a.T]


def fit(arm,seed,tr,va):
    loc=location(arm,seed);loc.mkdir(exist_ok=True,parents=True)
    if (loc/'fit.json').exists():return w.read_json(loc/'fit.json')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=new(arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.0001)
    best,center,mu=validate(arm,net,va,seed);pick=0
    curve=[dict(epoch=0,mse=best,var=center,mean=mu)];torch.save(net.state_dict(),loc/'best.pt')
    for epoch in range(1,101):
        order=rng.permutation(len(tr.ids));assert len(np.unique(order))==len(order)
        total=0;w.sync();tic=time.perf_counter()
        for idx in torch.as_tensor(order,device=w.DEVICE).split(16):
            z=prediction(arm,net,tr,idx,seed);loss=((tr.y[idx]-z)/.02).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            total+=float(loss.detach())*len(idx)*.02**2
        w.sync();seconds=time.perf_counter()-tic
        score,center,mu=validate(arm,net,va,seed);assert np.isfinite(score)
        curve.append(dict(epoch=epoch,mse=score,var=center,mean=mu,training=total/len(order),seconds=seconds,
                          order=hashlib.sha256(order.tobytes()).hexdigest(),lr=opt.param_groups[0]['lr']))
        if score<best:
            best=score;pick=epoch;torch.save(net.state_dict(),loc/'best.pt')
        if epoch in (20,50):
            early=min(r['mse'] for r in curve if r['epoch']<=epoch-epoch//4)
            if best>=early*.9975:break
            opt.param_groups[0]['lr']*=.4
    rec=dict(arm=arm,seed=seed,selected=pick,epochs=epoch,params=sum(v.numel() for v in net.parameters()),
             targets=len(tr.ids),files=len(set(r[0] for r in tr.ids)),sha=w.digest(loc/'best.pt'),curve=curve)
    w.save_json(loc/'fit.json',rec);print(arm,seed,epoch,pick,round(best,10),flush=True)
    return rec


def main():
    tr,va=Panel('fit'),Panel('selection')
    for p in [tr,va]:public_pair(tr,p)
    results={};parts=[]
    for seed in SEEDS:
        for p in [tr,va]:p.prep(seed)
        base=(va.y-va.base[seed]).double();e=(va.y-va.ref[seed]).double()
        parts.append(dict(seed=seed,mu=va.summary((mean(base).square()-mean(e).square()).mean((1,2,3,4,5))),
                          var=va.summary(((base-mean(base)).square()-(e-mean(e)).square()).mean((1,2,3,4,5)))))
        for a in CONTROLS+('Dmean','Dfull','extraMean'):results[a,seed]=fit(a,seed,tr,va)
    active=list(CONTROLS)+['Dmean','Dfull','extraMean']
    def val(a,col):
        return np.array([results[a,s]['curve'][results[a,s]['selected']][col] for s in SEEDS])
    gain=1-val('Dfull','var')/val('Dmean','var')
    compact=bool(gain.mean()>=.01 and (gain>0).sum()>=2)
    decision=bool(np.mean([p['mu'] for p in parts])>0)
    extras=(['compact'] if compact else [])+(['pool'] if decision else [])
    for a in extras:
        for s in SEEDS:results[a,s]=fit(a,s,tr,va)
    active+=extras
    best_dyn=min(['Dmean','Dfull']+(['compact'] if compact else []),key=lambda a:val(a,'mse').mean())
    combined=[]
    with torch.no_grad():
        for s in SEEDS:
            m=restore('extraMean',s);d=restore(best_dyn,s)
            z=torch.cat([correction(m,va.subset(slice(i,i+1)))+correction(d,va.subset(slice(i,i+1))) for i in range(len(va.ids))])
            combined.append(va.summary((va.y-(va.ref[s]+z)).double().square().mean((1,2,3,4,5))))
    joint=bool(np.mean(combined)<min(val('extraMean','mse').mean(),val(best_dyn,'mse').mean()))
    w.save_json(OUT/'A0-freeze.json',dict(protocol=w.digest(HERE/'protocol.json'),reference=w.digest(OUT/'reference.json'),
        registry=w.digest(OUT/'registry.json'),arms=active,weights={f'{a}/{s}':results[a,s]['sha'] for a in active for s in SEEDS},
        validation_map_parts=parts,compact=compact,center_gain=gain.tolist(),adaptation=decision,
        best_dynamic=best_dyn,joint=joint,joint_validation=combined))
    print('locked',decision,compact,gain,best_dyn,joint,flush=True)


if __name__=='__main__':w.setup();main()
