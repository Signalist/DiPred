"""Conditional assimilation of physically issued fields in an orthonormal spatial basis."""
import math
import torch
from torch import nn
from transport_stencil import blocks,field
from projected_issue import context
from dataset_v5 import ROOT

def matrices(dev):
    k=torch.arange(8,device=dev)
    mat=torch.cos((math.pi/8)*k[:,None]*(k[None,:]+.5))*.5
    mat[0]/=math.sqrt(2)
    zones=k[:,None].maximum(k[None,:])
    return mat,[zones==0,zones==1,(zones>=2)&(zones<=3),zones>=4]

def coeff(b,mat):
    c=b.reshape(*b.shape[:-1],2,8,8);return mat@c@mat.T

def analyse(x,q,s,a,hide):
    mat,zones=matrices(x.device)
    cx=coeff(blocks(x-x.mean(2,keepdim=True)),mat)
    ca=coeff(blocks(a-x[:,:,-1:]),mat)
    gap=coeff(blocks((s if hide else q)-a),mat);sg=coeff(blocks(s-a),mat)
    obs=coeff(context(x),mat)
    recent=cx[:,-1:]-cx[:,-2:-1]
    gp=gap-torch.cat([gap[:,:1],gap[:,:-1]],dim=1)
    temps=(cx[:,1:]-cx[:,:-1])
    by=[]
    for i,zone in enumerate(zones):
        def sel(z):return z[...,zone].flatten(-2)
        g,h,act,inc,r=[sel(z) for z in (gap,sg,cx,ca,recent)]
        ob=sel(obs)
        rms=lambda z:z.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
        angle=lambda z,v:((z*v).mean(-1,keepdim=True)/(rms(z)*rms(v))).clamp(-1,1)
        vol=rms(act).square().mean(1,keepdim=True).sqrt()
        shape=g.shape[:-1]+(1,)
        expand=lambda z:z.expand(shape)
        f=[expand(vol.log()),expand((rms(sel(temps)).mean(1,keepdim=True)/vol).log()),expand((rms(r)/vol).log()),vol.new_full(shape,i/3),expand(torch.linspace(0,1,20,device=x.device)[None,:,None,None,None])]
        for z in (g,h,inc):f.append((rms(z)/vol).log())
        f+=[angle(g,h),angle(g,inc),angle(h,inc),angle(g,r),angle(h,r)]
        ob1,ob2,ob3=ob.unbind(-2)
        f+= [(rms(z)/vol).log() for z in (ob1,ob2,ob3)]
        f+= [angle(z,p) for z in (ob1,ob2,ob3) for p in (g,h,inc,r)]
        # Axis -3 stores the two physical velocity components after the coefficient transform.
        paths=torch.stack([g,h,sel(gap.flip(-3)),sel(gp),ob1,ob2,ob3,sel(obs.select(-4,2).flip(-3))],-2)
        by.append((torch.cat(f,-1).clamp(-20,20),paths))
    return by,(mat,zones)

class BandHead(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(28,56),nn.SiLU(),nn.Linear(56,48),nn.SiLU(),nn.Linear(48,9))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f):
        if self.arm=='scalar':
            f=torch.zeros_like(f)
        elif self.arm=='blend':
            # Space/time coefficients may change; entire patch shares coefficients across spatial bands.
            f=f.mean(-2,keepdim=True).expand_as(f)
        elif self.arm=='square':
            f=f.clone();f[...,16:]=0.
        v=self.net(f)
        w=torch.cat([v[...,:2]-1.5,torch.zeros_like(v[...,:1])],-1).softmax(-1)
        val=torch.cat([w[...,:2],.75*v[...,2:8].tanh()],-1)
        if self.arm in ('scalar','blend','band'):val=torch.cat([val[...,:2],val[...,2:]*0],-1)
        if self.arm=='square':val=torch.cat([val[...,:4],val[...,4:]*0],-1)
        return val

def deploy(net,by,coords,a):
    f=torch.stack([r[0] for r in by],-2);c=net(f);m,zones=coords
    n,t,ny,nx=f.shape[:4];co=f.new_zeros(n,t,ny,nx,2,8,8)
    for i,((_,p),zone) in enumerate(zip(by,zones)):
        val=(c[...,i,:,None]*p).sum(-2)
        co[...,zone]=val.reshape(n,t,ny,nx,2,-1)
    return a+field((m.T@co@m).flatten(-3))
