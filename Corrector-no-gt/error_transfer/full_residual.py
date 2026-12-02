"""Directly supervised full-field corrector for one original DiPred trajectory."""
import torch
from torch import nn
import torch.nn.functional as F

from flow import Native
from .data import ROOT
from .field_warp import warp
from .full_residual_recurrence import ErrorRecurrence
from .full_residual_resolution import TemporalResolution
from .full_residual_context import PatchContext
from .full_residual_support import PrefixSupport


def name(width,interaction,objective,seed,variant=""):
    suffix="_"+variant if variant else ""
    if variant and not variant.isalnum():raise ValueError(variant)
    return f"full_residual_w{width}_{interaction}_{objective}_s{seed}{suffix}"


def weights(width,interaction,objective,seed,variant=""):
    return ROOT/"weights"/(name(width,interaction,objective,seed,variant)+".pt")


def draw(native,h):
    if torch.is_grad_enabled() and h.requires_grad:
        normalized=(h.contiguous()-native.mean)/native.std
        return native.net.rollout.__wrapped__(native.net,normalized,sign=0)*native.std+native.mean
    return native(h.contiguous())


class FrameBlock(nn.Module):
    def __init__(self,width,lag,interaction):
        super().__init__()
        self.lag=lag
        self.interaction=interaction
        self.spatial=nn.Conv2d(width,width,3,padding=1)
        self.combine=nn.Conv2d(3*width,width,1)

    def forward(self,z,n):
        a=F.silu(self.spatial(z)).unflatten(0,(n,20))
        if self.interaction=="temporal":
            t=torch.arange(20,device=z.device)
            left=a.index_select(1,(t-self.lag).clamp_min(0))
            right=a.index_select(1,(t+self.lag).clamp_max(19))
        else:
            # Same triple of inputs, parameters and learned spatial convolutions.
            # Shift channels within the same frame to remove future-frame interaction.
            left=a.roll(self.lag,2)
            right=a.roll(-self.lag,2)
        return z+self.combine(torch.cat((left,a,right),2).flatten(0,1))


class FullResidual(nn.Module):
    def __init__(self,width,interaction,geometry=False,architecture="local",target="direct"):
        super().__init__()
        if width<8 or interaction not in ("independent","temporal"):
            raise ValueError((width,interaction))
        self.target=target
        self.geometry=geometry
        self.warp_action="moving"
        self.observe_geometry=None
        self.position_only=False
        if architecture not in ("local","patch","support","decoder","issued","recurrence","resolution","resolutionbag"):
            raise ValueError(architecture)
        self.architecture=architecture
        self.decoder_adapter=nn.Conv2d(48,width*2,1) if architecture in ("decoder","issued","recurrence") else None
        self.recurrence=ErrorRecurrence(width,interaction=="temporal") if architecture=="recurrence" else None
        self.support=PrefixSupport(width) if architecture=="support" else None
        self.global_context=PatchContext(width,interaction) if architecture=="patch" else None
        self.width=width
        self.interaction=interaction
        self.history=nn.Sequential(nn.Conv2d(86,width,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,width,3,stride=2,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,width,3,padding=2,dilation=2))
        if architecture in ("resolution","resolutionbag"):
            mode="independent" if interaction=="independent" else "bag" if architecture=="resolutionbag" else "ordered"
            self.resolution=TemporalResolution(width,mode)
            self.future=nn.Conv2d(2,width,3,padding=1,stride=2)
            self.blocks=nn.ModuleList()
        else:
            self.resolution=None
            self.future=nn.Conv2d(4,width,3,padding=1,stride=2)
            self.blocks=nn.ModuleList([FrameBlock(width,lag,"independent" if architecture in ("patch","support","recurrence") else interaction) for lag in (1,4)])
        self.decode=nn.Sequential(nn.Conv2d(width+4,width//2,3,padding=1),nn.SiLU(),nn.Conv2d(width//2,6 if geometry else 4,1))
        nn.init.zeros_(self.decode[-1].bias)
        nn.init.normal_(self.decode[-1].weight,std=.01)
        phase=torch.linspace(-1.,1.,20)
        self.register_buffer("lead",torch.stack((phase,phase.square()),1).view(1,20,2,1,1))

    def prepare(self,x):
        mu=x.mean(2,keepdim=True)
        scale=(x-mu).square().mean((1,2,3,4),keepdim=True).clamp_min(.005**2).sqrt()
        speed=x.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        operator=self.support.fit_prefix(x,mu,scale,speed) if self.support is not None else None
        return (mu,scale,speed,((x-mu)/scale).flatten(1,2),operator)

    def issue(self,native,ctx,h,t):
        feature=None
        if self.architecture in ("decoder","recurrence"):
            count=0
            def read(module,args):
                nonlocal feature,count
                count+=1
                feature=args[0]
            hook=native.net.net.out.register_forward_pre_hook(read)
            try:
                b=draw(native,h)
            finally:
                hook.remove()
            if count!=4 or feature.shape!=(len(h),48,32,64):
                raise RuntimeError("unexpected decoder inputs in the original four-call sampler")
        else:
            b=draw(native,h)
        a,c=self(ctx,h,b,t,feature)
        return b,a,c

    def forward(self,ctx,h,b,t,feature=None):
        mu,scale,speed,initial,operator=ctx
        n,c,nt,ny,nx=b.shape
        unit=torch.ones_like(mu[:,0])
        meta=torch.cat((mu[:,:,0]/speed[:,0],unit*(scale[:,0]/.02).log(),
                        unit*(speed[:,0]/.2).log(),unit*(t/(80+t)),unit*float(t==0)),1)
        env=self.history(torch.cat((initial,((h-mu)/scale).flatten(1,2),meta),1))
        carrier=h if self.target=="blindfuture" else b
        bf=((carrier-mu)/scale).transpose(1,2)
        local=torch.cat((bf,self.lead.expand(n,-1,-1,ny,nx)),2).flatten(0,1)
        if self.resolution is None:
            z=(self.future(local).unflatten(0,(n,20))+env[:,None]).flatten(0,1)
        else:
            frame_features=self.future(bf.flatten(0,1)).unflatten(0,(n,20))
            z=self.resolution(frame_features,env)
        if self.decoder_adapter is not None:
            if self.architecture=="issued":
                # Forty per-frame component maps and eight legitimate summary maps.
                feature=torch.cat((bf.transpose(1,2).flatten(1,2),bf.mean(1),bf.std(1,unbiased=False),
                                   (h.mean(2)-mu[:,:,0])/scale[:,0],mu[:,:,0]/speed[:,0]),1)
            if feature is None:
                raise ValueError("decoder architecture requires the current frozen decoder feature")
            norm=feature.square().mean((2,3),keepdim=True).clamp_min(1e-8).rsqrt()
            gain,bias=self.decoder_adapter(F.avg_pool2d(feature*norm,2)).chunk(2,1)
            z=(z.unflatten(0,(n,20))*(1+.25*gain.tanh()[:,None])+bias[:,None]).flatten(0,1)
        if self.support is not None:
            z=z+self.support(operator,h,b,mu,scale,speed)
        for block in self.blocks:
            z=block(z,n)
        if self.recurrence is not None:
            z=self.recurrence(z,env)
        if self.global_context is not None:
            z=self.global_context(z,initial.reshape(n,2,20,ny,nx),(h-mu)/scale,mu,speed)
        z=F.interpolate(z,size=(ny,nx),mode="bilinear",align_corners=False)
        heads=self.decode(torch.cat((z,local),1)).unflatten(0,(n,20)).transpose(1,2)
        if not self.geometry:
            heads=heads*scale
            if self.target in ("future","blindfuture"):
                # These are separately trained direct-future controls; reconstruct
                # an absolute field around the measured prefix mean. The blind
                # control receives its own history in the current-field slots.
                return mu-b+heads[:,:2],heads[:,2:]
            return heads[:,:2],heads[:,2:]
        # One locally shared displacement for the two physical components.
        # Five temporal knots reproduce the screened two-pixel displacement family.
        knots=F.adaptive_avg_pool3d(heads[:,:2],(5,4,8)).tanh()
        d=2*F.interpolate(knots,size=(20,ny,nx),mode="trilinear",align_corners=True)
        if self.warp_action=="clear":
            moved=b
        elif self.warp_action=="reverse":
            moved=warp(b,-d)
        elif self.warp_action=="symmetric":
            moved=(warp(b,d)+warp(b,-d))*.5
        elif self.warp_action=="static":
            moved=warp(b,d.mean(2,keepdim=True).expand_as(d))
        else:
            moved=warp(b,d)
        amplitude=1+.3*heads[:,2:4].tanh()
        numeric=scale*heads[:,4:]
        if self.position_only:
            amplitude=torch.ones_like(amplitude)
            numeric=torch.zeros_like(numeric)
        if self.observe_geometry is not None:
            self.observe_geometry(b,d,amplitude,numeric)
        return amplitude*moved-b,numeric



class Forecast:
    def __init__(self,width=32,interaction="independent",objective="direct",seed=42,variant=""):
        self.base=Native()
        ck=torch.load(weights(width,interaction,objective,seed,variant),map_location="cuda")
        self.net=FullResidual(width,interaction,geometry=objective in ("warp","warpfirst"),
                              architecture=ck["config"].get("architecture","local"),target=objective).cuda().eval()
        self.net.load_state_dict(ck["model"])
        self.net.position_only=ck.get("position_only",False)

    @torch.inference_mode()
    def __call__(self,x,horizon,observe=None):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.is_cuda or x.dtype!=torch.float32 or not len(x):
            raise ValueError("expected nonempty CUDA float32 input [batch,2,20,32,64]")
        if not 20<=horizon<=960 or horizon%20:
            raise ValueError("horizon must contain whole 20-frame windows, up to 960")
        ctx=self.net.prepare(x)
        h=x
        blocks=[]
        for t in range(0,horizon,20):
            b,first,second=self.net.issue(self.base,ctx,h,t)
            v=(b+first+second).contiguous()
            if observe is not None:
                observe(t,h,b,v)
            h=v
            blocks.append(h)
        return torch.cat(blocks,2)


if __name__=="__main__":
    import argparse
    from pathlib import Path
    import numpy as np

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--width",type=int,default=64)
    parser.add_argument("--interaction",choices=("independent","temporal"),default="independent")
    parser.add_argument("--objective",choices=("direct","split","warp","warpfirst","future","blindfuture"),default="direct")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--variant",default="")
    parser.add_argument("--horizon",type=int,default=200)
    args=parser.parse_args()
    initial=np.load(args.prefix,allow_pickle=False)
    single=initial.ndim==4
    if single:initial=initial[None]
    if initial.dtype!=np.float32 or not np.isfinite(initial).all():
        parser.error("expected a finite float32 velocity prefix")
    model=Forecast(args.width,args.interaction,args.objective,args.seed,args.variant)
    array=model(torch.from_numpy(np.ascontiguousarray(initial)).cuda(),args.horizon).cpu().numpy()
    np.save(args.output,array[0] if single else array,allow_pickle=False)
