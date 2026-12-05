"""Infer a signed, spatially local displacement from realized support errors; deform issued fields."""
import torch
from torch import nn
from dataset_v5 import ROOT,Reference
from spectral_state import prior_fields,restore_parts
from history import experts

D=8
def blocks(z):
    # Joint velocity components, each 8 by 8 patch; [N,T,4,8,128].
    n,c,t,hh,ww=z.shape
    return z.reshape(n,c,t,4,8,8,8).permute(0,2,3,5,1,4,6).reshape(n,t,4,8,-1)

def field(z):
    n,t,a,b,k=z.shape
    return z.reshape(n,t,4,8,2,8,8).permute(0,4,1,2,5,3,6).reshape(n,2,t,32,64)

def derivative(z,dim):
    # Centered first differences with replicated boundary values.
    n=z.shape[dim];ix=torch.arange(n,device=z.device)
    return .5*(z.index_select(dim,(ix+1).clamp_max(n-1))-z.index_select(dim,(ix-1).clamp_min(0)))

def dot(a,b):return (a*b).mean(-1)

def support(x):
    evidence=[]
    for cut in (10,12):
        short=x[:,:,:cut];target=x[:,:,cut:cut+8]
        fs=experts(short,8)
        rows=[]
        for j in (1,4,5):
            p=fs[:,:,j]
            residual=blocks(target-p);gx=blocks(derivative(p,-1));gy=blocks(derivative(p,-2))
            a=dot(gx,gx);b=dot(gx,gy);c=dot(gy,gy)
            rhs1=dot(gx,residual);rhs2=dot(gy,residual)
            ridge=.08*(a+c)+1e-10
            determinant=((a+ridge)*(c+ridge)-b.square()).clamp_min(1e-20)
            dx=((c+ridge)*rhs1-b*rhs2)/determinant
            dy=((a+ridge)*rhs2-b*rhs1)/determinant
            denom=(dot(residual,residual)*(a+c)+1e-18).sqrt()
            rows+= [dot(residual,residual),dx.clamp(-4,4),dy.clamp(-4,4),rhs1/denom,rhs2/denom]
        evidence.append(torch.stack(rows,-1))
    a=torch.stack(evidence).mean(0)
    code=torch.stack([a[:,s:e].mean(1) for s,e in ((0,2),(2,5),(5,8))],1)
    band=torch.as_tensor([0]*2+[1]*3+[2]*15,device=x.device)
    return code.index_select(1,band)

def design(x,q,h,e):
    m=x.mean(2,keepdim=True);last=x[:,:,-1:];xc=blocks(x-m)
    var=xc.square().mean((1,-1),keepdim=True).squeeze(-1).clamp_min(1e-9)
    ref=q-e;his=h-e
    ps=[ref,his]
    for p in (q,h,e):
        ps+=[derivative(p,-1),derivative(p,-2)]
    basis=torch.stack([blocks(v) for v in ps],-2)
    gap,bias=blocks(ref),blocks(his)
    ep=blocks(e-m);dx=blocks(derivative(e,-1));dy=blocks(derivative(e,-2))
    log=lambda z:z.clamp_min(1e-9).log().clamp(-18,18)
    def angle(p,v):return dot(p,v)/(dot(p,p)*dot(v,v)+1e-18).sqrt()
    gapvar=dot(gap,gap)/var
    fh=[log(var),log(gapvar),log(dot(bias,bias)/var),log(dot(ep,ep)/var),
        log(dot(blocks(q-m),blocks(q-m))/var),log(dot(blocks(q[:,:,:1]-last),blocks(q[:,:,:1]-last))/var),
        log(dot(xc[:,1:]-xc[:,:-1],xc[:,1:]-xc[:,:-1]).mean(1,keepdim=True)/var),
        angle(gap,bias),angle(gap,dx),angle(gap,dy),angle(gap,ep),angle(bias,ep),
        torch.linspace(0,1,20,device=x.device)[None,:,None,None]]
    f=torch.stack([a.expand_as(gapvar) for a in fh],-1)
    sup=support(x).clone()
    for k in (0,5,10):sup[...,k]=log(sup[...,k]/var)
    return torch.cat([f,sup],-1),basis

class Stencil(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(28,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,9))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():self.net[-1].bias[:3]=torch.tensor([-3.,-1.,1.])
    def forward(self,f):
        if self.arm in ('power','raw'):
            f=f.clone()
            if self.arm=='raw':f[...,13:]=0.
            else:
                for j in (13,18,23):f[...,j+1:j+5]=0.
        if self.arm=='mismatch':
            f=torch.cat([f[...,:13],f[...,13:].roll((2,4),(-3,-2))],-1)
        out=self.net(f);w=out[...,:3].softmax(-1)
        # Coefficients multiply pixel-scale spatial derivatives of each independently issued forecast.
        shift=2.5*out[...,3:].tanh()*w.repeat_interleave(2,-1)
        if self.arm=='blend':shift=shift*0
        return torch.cat([w[...,:2],shift],-1)
    def issue(self,f,p,e):
        c=self(f)
        return e+field((c.unsqueeze(-1)*p).sum(-2))

class StencilBatch:
    def __init__(self,arms,seeds,tag):
        self.nets={}
        for a in arms:
            for s in seeds:
                m=Stencil(a).cuda().eval()
                m.load_state_dict(torch.load(ROOT/f'stencil_{a}_{tag}_{s}.pt')['weights'])
                self.nets[a,s]=m
    def __call__(self,x,q,h,e):
        out={}
        for noq in (True,False):
            items=[(a,s,m) for (a,s),m in self.nets.items() if (a=='x_only')==noq]
            if items:
                f,p=design(x,e if noq else q,h,e)
                for a,s,net in items:out[f'{a}_{s}']=net.issue(f,p,e)
        return out

class StencilIssue:
    def __init__(self,arm,seed,tag):
        self.hist=restore_parts('learned_risk',42);self.ref=Reference();self.models=StencilBatch([arm],[seed],tag)
    @torch.no_grad()
    def __call__(self,x,b,v):
        h,e=prior_fields(self.hist,x);result=self.models(x,self.ref(x,b,v),h,e);return next(iter(result.values()))
