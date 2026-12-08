"""Learn local window corrections on a fixed CL predictor, including optional spatial transport."""
import torch
from torch import nn
import torch.nn.functional as F
from research.temporal_residual.episode import Episode,step
from research.temporal_residual.evaluation import Forecast
from research.observable_dynamics.shared import Shared
from research.temporal_residual.data import Native


class DifferentiableNative(Native):
    def forward(self,h):
        if not torch.is_grad_enabled() or not h.requires_grad: return super().forward(h)
        self.calls+=1
        z=(h-self.mean)/self.std
        # Exact original rollout body, removing only its inference no_grad wrapper.
        y=type(self.predictor).rollout.__wrapped__(self.predictor,z,seed=500000,sign=0)
        return y*self.std+self.mean


class Foundation:
    def __init__(self,task,seed,native):
        self.task=task
        if task=="unobserved":self.net=Episode("episode_plain",task,seed,native)
        else:self.net=Shared("spectral-plain",seed,native)

    def issue(self,initial,h,j,prior,b=None):
        if self.task=="unobserved":
            s,b=self.net.base.issue(h,b)
            p=s if j==0 else step(self.net.weights[j-1],"current",initial,h,s,None)
            return p,b,s
        from research.observable_dynamics.shared import features
        from research.temporal_residual.conditional import invert
        b,s,tile=self.net.fields(h,b)
        x=features("spectral-plain",initial,h,s,tile,prior,0)
        return tile+invert(x@self.net.w,tile),b,tile


def pooled(x): return x.unflatten(2,(5,4)).mean(3).flatten(1,2)


class Window(nn.Module):
    def __init__(self,kind,width=24):
        super().__init__()
        self.kind=kind
        self.legacy_sum_order=False
        self.stem=nn.Conv2d(36,width,3,padding=1)
        self.local=nn.Conv2d(width,width,3,padding=2,dilation=2)
        self.wide=nn.Conv2d(width,width,3,padding=4,dilation=4)
        self.gate=nn.Sequential(nn.Conv2d(8,12,1),nn.SiLU(),nn.Conv2d(12,width,1))
        self.output=nn.Conv2d(width,42,1)
        self.move=nn.Conv2d(width,60,1)
        for m in (self.output,self.move): nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        y,x=torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,64),indexing="ij")
        self.register_buffer("grid",torch.stack([x,y],-1)[None])

    def forward(self,initial,h,b,p,prior,j,q_age=None):
        hm=h.mean(2,keepdim=True);im=initial.mean(2,keepdim=True)
        hc=(h-hm)/.02
        x=torch.cat([pooled(hc),pooled((p-hm)/.02),pooled((b-p)/.02),
                     hm.squeeze(2)/.15,(im-hm).squeeze(2)/.02,prior.squeeze(2)/.02],1)
        if self.kind=="J-C":
            t=(j if q_age is None else q_age)/8.
            q=torch.ones_like(x[:,:8])*x.new_tensor([t,t*t,1-t,(1-t)**2,t**3,(1-t)**3,1.,float(t==0)])[None,:,None,None]
        else:
            q=torch.cat([hc.square().mean(2).add(1e-8).sqrt(),
                         hc.diff(dim=2).square().mean(2).add(1e-8).sqrt(),
                         (initial-im).square().mean(2).add(1e-12).sqrt()/.02,
                         (p-p.mean(2,keepdim=True)).square().mean(2).add(1e-12).sqrt()/.02],1)
        z=F.silu(self.stem(x))
        z=F.silu(z+self.local(z))
        z=F.silu(z+self.wide(z))*(1+self.gate(q).tanh())
        out=self.output(z)
        mu,dyn=out[:,:2,None],out[:,2:].unflatten(1,(2,20))
        move=self.move(z).unflatten(1,(3,20))
        if self.kind=="W-WARP":
            disp=move[:,:2].tanh().permute(0,2,3,4,1)*move.new_tensor([12/63,12/31])
            coords=self.grid+disp.flatten(0,1)
            last=hc[:,:,-1:].expand(-1,-1,20,-1,-1).transpose(1,2).reshape(-1,2,32,64)
            sample=F.grid_sample(last,coords,align_corners=True,padding_mode="border").unflatten(0,(len(h),20)).transpose(1,2)
            aug=sample*move[:,2:3].tanh()
        else:
            aug=sum(hc[:,:,k:k+1]*move[:,i:i+1].tanh() for i,k in enumerate((3,11,19)))
        dyn=dyn+aug
        if self.legacy_sum_order:
            return p+.02*(mu+dyn-dyn.mean(2,keepdim=True))
        centered=dyn-dyn.mean(2,keepdim=True)
        return p+.02*(centered if self.kind=="J-Z" else mu+centered)
