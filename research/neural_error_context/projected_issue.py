"""Source-learned residual field in a backbone subspace conditioned on signed observed proxy errors."""
import torch
from torch import nn
from dataset_v5 import ROOT,Reference
from innovation_geometry import geometry
from transport_stencil import blocks,field,derivative
from spectral_history import SpectralHistory
from history import experts

def rms(a):
    return a.square().mean(-1).clamp_min(1e-14).sqrt()

def cosine(a,b):
    return ((a*b).mean(-1)/(rms(a)*rms(b))).clamp(-1.,1.)

def context(x):
    parts=[]
    for cut in (10,12):
        p=experts(x[:,:,:cut],8)
        errors=[blocks(x[:,:,cut:cut+8]-p[:,:,j]) for j in (1,4,5)]
        parts.append(torch.stack([torch.stack([a[:,i:j].mean(1) for i,j in ((0,2),(2,5),(5,8))],1) for a in errors],-2))
    idx=torch.tensor([0]*2+[1]*3+[2]*15,device=x.device)
    return (.5*(parts[0]+parts[1])).index_select(1,idx)

def representations(x,h,e,s,d,qd,par,novel,arm):
    if arm=='raw_q':
        par=qd
        novel=torch.zeros_like(qd)
    elif arm=='parallel':
        novel=torch.zeros_like(qd)
    elif arm=='x_only':
        par=blocks(e-s)
        novel=torch.zeros_like(qd)
    ctx=context(x)
    var=rms(blocks(x-x.mean(2,keepdim=True))).square().mean(1,keepdim=True).clamp_min(1e-10).sqrt()
    motion=blocks(x[:,:,-1:]-x[:,:,-3:-2])
    hs,es=blocks(h-s),blocks(e-s)
    dx=blocks(derivative(s,-1))
    dy=blocks(derivative(s,-2))
    # The final three paths are physical spatial and temporal changes of the filtered innovation.
    nf=field(novel+par)
    tangent=blocks(nf-torch.cat([nf[:,:,:1],nf[:,:,:-1]],2))
    basis=torch.stack([par,novel,hs,es,dx,dy,blocks(derivative(nf,-1)),blocks(derivative(nf,-2)),tangent],-2)
    magnitude=rms(basis)
    unit=basis/magnitude[...,None]
    activity=(rms(motion)/var).clamp_min(1e-8).log().expand_as(magnitude[...,0])
    scale=var.expand_as(magnitude[...,0])
    f=[scale.log().clamp(-20,10),activity,(rms(blocks(x[:,:,-1:]-x.mean(2,keepdim=True)))/var).clamp_min(1e-8).log().expand_as(activity),
       torch.linspace(0,1,20,device=x.device)[None,:,None,None].expand_as(activity)]
    f+=list((magnitude/var[...,None]).clamp_min(1e-8).log().unbind(-1))
    for v in (par,novel,hs):
        f+=[cosine(v,a) for a in (es,dx,dy,motion)]
    # Every support vector is an actual signed proxy error wholly inside X. It is compared to the issued innovation.
    sq=(rms(ctx)/var[...,None]).clamp_min(1e-8).log()
    alignment=torch.stack([cosine(ctx,v.unsqueeze(-2)) for v in (par,novel,hs,es,dx,dy)],-1).flatten(-2)
    if arm=='mismatch':
        sq=sq.roll((2,4),(-3,-2));alignment=alignment.roll((2,4),(-3,-2))
    if arm in ('power','no_support'):
        alignment=torch.zeros_like(alignment)
    if arm=='no_support':sq=torch.zeros_like(sq)
    f+=list(sq.unbind(-1))+list(alignment.unbind(-1))
    return torch.stack(f,-1).clamp(-20,20),unit,scale

class Projected(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.net=nn.Sequential(nn.Linear(46,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,9))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,inputs,scale):
        return 3*scale[...,None]*self.net(inputs).tanh()

class ProjectedIssue:
    def __init__(self,arm='signed',tag='multi',seed=42):
        self.hist=SpectralHistory();self.ref=None if arm=='x_only' else Reference()
        self.net=Projected(arm).cuda().eval()
        self.net.load_state_dict(torch.load(ROOT/f'project_{arm}_{tag}_{seed}.pt')['weights'])
    @torch.inference_mode()
    def __call__(self,x,b=None,v=None):
        arm=self.net.arm
        # Zero reference avoids DiPred construction or use for the X-only competitor.
        q=torch.zeros_like(x) if self.ref is None else self.ref(x,b,v)
        h,e,s,d,qd,par,n=geometry(self.hist,x,q)
        f,u,r=representations(x,h,e,s,d,qd,par,n,arm)
        return s+field((self.net(f,r)[...,None]*u).sum(-2))
