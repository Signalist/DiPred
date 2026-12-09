"""Six-dimensional causal identification, one statistic per velocity component and lead."""
import torch
from research.transfer180.online import Online,features,stats,coefficients,UNIT
from .common import parent_model

def exact(g,q,prior,base):
    a=prior.double()+g.double()
    rhs=q.double()+(prior.double()@base.double().unsqueeze(-1)).squeeze(-1)
    return torch.linalg.solve(a,rhs.unsqueeze(-1)).squeeze(-1).to(base.dtype)

def update_rule(mode,hist,base,old,prior):
    g,q=hist[-1]
    if mode=='frozen':return base
    if mode in ('last','cum','repeat2','early_only'):
        old=base if mode=='last' else old
        new=coefficients(g,q,prior,base,old,.5,1.)
        if mode=='repeat2':new=coefficients(g,q,prior,base,new,.5,1.)
        return new
    if mode in ('prefix','window'):
        rows=hist if mode=='prefix' else hist[-3:]
        g,q=[torch.stack(v).mean(0) for v in zip(*rows)]
        return coefficients(g,q,prior,base,base,.5,1.)
    if mode=='last_exact':return exact(g,q,prior,base)
    if mode=='duplicate_exact':return exact(len(hist)*g,len(hist)*q,prior,base)
    g,q=[torch.stack(v).sum(0) for v in zip(*hist)]
    if mode=='exact':return exact(g,q,prior,base)
    if mode not in ('prefix_half','prefix_two','prefix_warm'):raise ValueError(mode)
    # Relaxed preconditioned Richardson for the exact same fixed-prior objective.
    a=g+prior;rhs=q+(prior@base.unsqueeze(-1)).squeeze(-1)
    v=old if mode=='prefix_warm' else base
    for _ in range(2 if mode=='prefix_two' else 1):
        grad=rhs-(a@v.unsqueeze(-1)).squeeze(-1)
        v=v+.5*torch.linalg.solve(a,grad.unsqueeze(-1)).squeeze(-1)
    return v

def transform(x,weight):
    return x if weight is None else x+weight@torch.tanh(x)

class Estimator:
    use_prefix=True
    def __init__(self,seed,mode='cum',parent='patch',shared=False,weights=None):
        original=Online(seed,'cum')
        self.patch=original.patch;self.base=original.base;self.prior=original.prior
        self.shared=shared;self.mode=mode;self.parent=parent;self.adapt=mode!='frozen'
        self.other=parent_model('B','B3-spatial-online',seed) if parent=='B3' else None
        self.mapping=None
        if weights:
            ck=torch.load(weights,map_location='cuda')
            self.base=ck.get('base',self.base);self.prior=ck.get('prior',self.prior);self.mapping=ck.get('mapping')
        self.reset()

    def reset(self):
        self.theta=self.base.clone();self.previous=self.theta.clone();self.history=[];self.pending=None
        if self.other:self.other.reset()

    def fields(self,h,b,anchor,state,k):
        p,x=features(self.patch,h,b,anchor,state,k)
        if self.other:p=b+self.other.delta(h,b,anchor,state,k)
        return p,transform(x,self.mapping)

    def correction(self,p,b,x,theta):
        return (p-b)+UNIT*(x*theta.unsqueeze(-1)).sum(-2).reshape_as(b)

    def delta(self,h,b,anchor,state,k):
        p,x=self.fields(h,b,anchor,state,k);self.pending=(p,x)
        return self.correction(p,b,x,self.theta)

    def update(self,h,b,anchor,state,k,y,z):
        p,x=self.pending;g,q,_=stats(x,(y-p)/UNIT)
        if self.shared:g=g.mean(-3,keepdim=True);q=q.mean(-2,keepdim=True)
        self.previous=self.theta
        self.history.append((g,q))
        self.theta=update_rule(self.mode,self.history,self.base,self.theta,self.prior)

class Legacy:
    use_prefix=True
    def __init__(self,seed,mode):
        self.reg=parent_model('B','B3-spatial-online',seed)
        self.mode=mode;self.adapt=mode!='frozen';self.reset()
    def reset(self):self.reg.reset()
    def delta(self,*args):return self.reg.delta(*args)
    def update(self,h,b,a,state,k,y,z):
        if self.mode=='frozen':return
        if self.mode=='original':return self.reg.update(h,b,a,state,k,y,z)
        from research.protocol180.models import matrix
        x=self.reg.features(h,b,a,state,k).double();w=self.reg.weights if self.reg.local is None else self.reg.local
        g=x.T@x/len(x);q=x.T@(matrix((y-b)/UNIT).double()-x@w.double())/len(x)
        self.reg.local=(w.double()+.5*torch.linalg.solve(g+self.reg.gram*self.reg.config['strength'],q)).float()
