"""Frozen, target-free forecast combinations. All forecasts and inputs are physical."""
import json
import numpy as np
import torch
from combine_data import ROOT, Library, NAMES, expand_weights, features, local_pool, meta, risk_logits, support
from combine_fit import cols, local_weights, soft, xgb

METHODS=tuple(NAMES)+tuple(f'{name}{k}' for k in (6,11) for name in ('constant','fforma','stack','median','synapse'))+('cov6',)


def measured_gram(errors):
    gs=[]
    for a,b in ((0,2),(2,5),(5,8)):
        e=errors[:,:,:,:,a:b];_,n,c,k,t,h,w=e.shape
        u=e.reshape(2,n,c,k,t,2,16,4,16).permute(1,2,5,7,3,0,4,6,8).reshape(n,c,2,4,k,-1)
        gs.append((u@u.transpose(-1,-2))/u.shape[-1])
    return torch.stack(gs,2)


def weighted_median(values,weights):
    ordered,indices=values.sort(dim=2)
    p=weights.gather(2,indices)
    index=(p.cumsum(2)<(.5*p.sum(2,keepdim=True))).sum(2,keepdim=True).clamp_max(p.shape[2]-1)
    return ordered.gather(2,index).squeeze(2)


def mediated(arr,errors,ratios,want_update,want_static):
    """Point-expert CRPS, 8-slot memory. Only internally issued medians enter the feedback."""
    k=arr.shape[2];memory=local_pool(errors.abs().mean(0))
    if k>6:
        sg=measured_gram(errors)
        ref=sg.diagonal(dim1=-2,dim2=-1).clamp_min(0).sqrt().median(-1).values.mean(2)
        ref=ref.repeat_interleave(16,-2).repeat_interleave(16,-1)
        extra=ref[:,:,None,None]*arr.new_tensor(ratios)[None,:,:,None,None,None]
        memory=torch.cat((memory,extra.expand(-1,-1,-1,8,-1,-1)),2)
    floor=1e-12+1e-5*memory.mean((2,3),keepdim=False)[:,:,None]
    fixed=1/(memory.mean(3)+floor)
    static=[];dynamic=[]
    for t,issue in enumerate(arr.unbind(3)):
        if want_static:static.append(weighted_median(issue,fixed))
        if want_update:
            pred=weighted_median(issue,1/(memory.mean(3)+floor));dynamic.append(pred)
            if t<19:
                obs=local_pool((issue-pred[:,:,None]).abs())
                memory=torch.cat((memory[:,:,:,1:],obs[:,:,:,None]),3)
    return (torch.stack(static,2) if static else None,torch.stack(dynamic,2) if dynamic else None)


class CombinationSuite:
    """Pass [B,2,20,32,64] tensors on CUDA. Returns {arm: full physical forecast}."""
    def __init__(self):
        self.lib=None;self.trees={}
        self.constants=json.loads((ROOT/'combine_constants.json').read_text())

    def tree(self,name):
        if name not in self.trees:
            b=xgb.Booster(params={'nthread':2})
            b.load_model(str(ROOT/f'combine_{name}.json'))
            b.set_param({'nthread':2})
            self.trees[name]=b
        return self.trees[name]

    @torch.inference_mode()
    def predict(self,x,b=None,v=None,arms=METHODS):
        arms=tuple(arms)
        invalid=set(arms)-set(METHODS)
        if invalid:raise ValueError(f'Unknown combinations {invalid}')
        big=any(a.endswith('11') or a in ('BIV','native','strong') for a in arms)
        if big:
            if b is None or v is None:raise ValueError('The eleven-member bank requires both frozen b and v.')
            if self.lib is None:self.lib=Library()
            arr,fields,inv=self.lib(x,b,v)
        else:
            fields=features(x)
            _,s,m,issued,r=fields
            arr=m[:,:,None]+s[:,:,None,None]*issued
            inv=m+s[:,:,None]*(risk_logits(r).softmax(2)*issued).sum(2)
        out={}
        for a in arms:
            if a in NAMES:
                if a=='empirical':out[a]=inv
                elif a=='H' and not big:
                    if self.lib is None:self.lib=Library()
                    out[a]=self.lib.hnet.from_features(fields)
                else:out[a]=arr[:,:,NAMES.index(a)]
        descriptor=None;back=None
        for k in (6,11):
            bank=arr[:,:,:k]
            const=f'constant{k}'
            if const in arms:out[const]=(bank*x.new_tensor(self.constants['pool'][str(k)])[None,None,:,None,None,None]).sum(2)
            for name in (f'fforma{k}',f'stack{k}'):
                if name not in arms:continue
                if descriptor is None:descriptor=meta(x,arr,fields).cpu().numpy()
                a=cols(descriptor,k) if big else descriptor
                p=soft(self.tree(name).inplace_predict(np.ascontiguousarray(a.reshape(-1,a.shape[-1])),predict_type='margin'))
                w=torch.from_numpy(p.reshape(*a.shape[:-1],k)).to(x.device)
                out[name]=(bank*expand_weights(w)).sum(2)
            fixed=f'median{k}';upd=f'synapse{k}'
            if fixed in arms or upd in arms:
                if back is None:back=support(x)
                a,d=mediated(bank,back,self.constants['extra_mae_ratio'],upd in arms,fixed in arms)
                if a is not None:out[fixed]=a
                if d is not None:out[upd]=d
        if 'cov6' in arms:
            if back is None:back=support(x)
            w=local_weights(measured_gram(back),self.constants['local']['lam']).permute(0,1,5,2,3,4)
            index=torch.tensor([0]*2+[1]*3+[2]*15,device=x.device)
            w=w.index_select(3,index).repeat_interleave(16,4).repeat_interleave(16,5)
            out['cov6']=(arr[:,:,:6]*w).sum(2)
        return out


class Combination:
    def __init__(self,arm):
        if arm not in METHODS:raise ValueError(arm)
        self.arm=arm;self.suite=CombinationSuite()

    def __call__(self,x,b=None,v=None):
        return self.suite.predict(x,b,v,[self.arm])[self.arm]
