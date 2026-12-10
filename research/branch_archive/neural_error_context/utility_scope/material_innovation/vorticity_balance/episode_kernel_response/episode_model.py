"""Learn physical query and observed-support features through an episodic ridge solve."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from prepare_prefix_direction import CUTS,common_observed,observed_examples

UNIT=.10
RANK=6
ARMS=("ridge_signed","ridge_absolute","ridge_mispaired","ridge_detached","direct_moment","ridge_without_explicit_native")


def coarse(x):
    return F.avg_pool3d(x,(1,4,4))


def basis_context(history,anchor,times):
    """Descriptor common to observed-cutoff and deployed query sites."""
    end=history[:,:,-1:]
    mean=history.mean(dim=2,keepdim=True)
    variation=history.diff(dim=2).square().mean(dim=2,keepdim=True).sqrt()
    raw=(end,end-history[:,:,-2:-1],end-mean,variation,anchor-end)
    values=[(a/UNIT).asinh().expand_as(anchor) for a in raw]
    n,_,t,h,w=anchor.shape
    t0=(times[:,None,:,None,None]/.4).expand(n,1,t,h,w)
    decay=(times[:,None,:,None,None]/.08).exp().reciprocal().expand_as(t0)
    return torch.cat((*values,t0,decay),dim=1)


def support_issue(x,rates,proxy,warp=None):
    """Issue each proxy strictly before reading the corresponding observed suffix."""
    # Two clocks share these ten observations exactly in the registered cylinder windows.
    observed=common_observed(x,rates)
    basis=[]; residual=[]
    for c in CUTS:
        history=coarse(observed[:,:,:c])
        if warp is None:
            forecast,truth,_=observed_examples(proxy,observed,c)
        else:
            from learn_observed_motion import examples
            forecast,truth,_,_=examples(warp,coarse(observed),c)
        ages=x.new_tensor((.04,.08)).expand(len(x),-1)
        basis.append(basis_context(history,forecast,ages))
        residual.append((truth-forecast)/UNIT)
    return torch.cat(basis,dim=2),torch.cat(residual,dim=2)


@dataclass
class Episode:
    current: torch.Tensor
    physics: torch.Tensor
    history_features: torch.Tensor
    outcomes: torch.Tensor
    history_only: torch.Tensor
    anchor: torch.Tensor

    def __len__(self):
        return len(self.anchor)

    def view(self,ids,arm):
        v=self.history_only if arm=="ridge_without_explicit_native" else self.physics
        return self.current[ids],v[ids],self.history_features[ids],self.outcomes[ids],arm


def stack(a,b):
    return Episode(*(torch.cat((getattr(a,k),getattr(b,k))) for k in Episode.__dataclass_fields__))


def build_inputs(x,rates,anchor,native,h,clean,proxy,warp=None,shared_dt=.04,model_dt=(.02,.04)):
    # For a previously used external facility, the authorized source-equivalent clock is explicit.
    past=coarse(common_observed(x,rates))
    anchor_low=coarse(anchor)
    clock=x.new_tensor(model_dt)[rates.long()-1]
    elapsed=clock[:,None]*torch.arange(1,21,device=x.device,dtype=x.dtype)[None]
    q=basis_context(past,anchor_low,elapsed)
    actual=(clean-anchor_low.unsqueeze(1)).flatten(1,2)
    explicit=torch.cat((actual,coarse(native-anchor),coarse(h-anchor)),dim=1)
    history=(coarse(h)-anchor_low)
    blank=history.repeat(1,6,1,1,1)
    s,y=support_issue(x,rates,proxy,warp)
    assert q.shape[1:]==(12,20,8,16) and explicit.shape[1:]==(12,20,8,16)
    assert s.shape[1:]==(12,6,8,16) and y.shape[1:]==(2,6,8,16) and shared_dt==.04
    return Episode(q,(explicit/UNIT).asinh(),s,y,(blank/UNIT).asinh(),anchor)


def tile(value):
    n,ch,t,h,w=value.shape
    assert h%2==w%2==0
    return value.reshape(n,ch,t,h//2,2,w//2,2).permute(0,3,5,2,4,6,1).reshape(n,h//2,w//2,4*t,ch)


def untile(value,h,w):
    n,hh,ww,k,t=value.shape
    assert (hh*2,ww*2)==(h,w)
    return value.permute(0,3,4,1,2).repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)


def matched_mismatch(e):
    alternate=e.unflatten(2,(-1,2)).flip(3).flatten(2,3).roll(4,dims=-1)
    want=e.norm(dim=1,keepdim=True)
    have=alternate.norm(dim=1,keepdim=True)
    perpendicular=torch.stack((-e[:,1],e[:,0]),dim=1)
    return torch.where(have>1e-9,alternate*want/have.clamp_min(1e-9),perpendicular)


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.descriptor=nn.Sequential(nn.Conv3d(12,14,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                      nn.Conv3d(14,12,(1,3,3),padding=(0,1,1)),nn.SiLU())
        self.basis=nn.Conv3d(12,RANK,1)
        self.current=nn.Sequential(nn.Conv3d(24,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,12,(3,1,1),padding=(3,0,0),dilation=(3,1,1)),nn.SiLU())
        self.query=nn.Conv3d(12,RANK,1)
        self.observed=nn.Sequential(nn.Conv3d(14,12,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                    nn.Conv3d(12,10,1))
        self.attention=nn.Conv3d(12,4,1)
        self.decoder=nn.Sequential(nn.Conv3d(32,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                   nn.Conv3d(16,2,1))
        self.log_damping=nn.Parameter(torch.tensor(-2.9))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def adaptive(self,feat,outcome,mode):
        x=tile(feat)
        if mode=="ridge_absolute":
            outcome=outcome.abs()
        elif mode=="ridge_mispaired":
            outcome=matched_mismatch(outcome)
        y=tile(outcome)
        xt=x.transpose(-2,-1)
        eye=torch.eye(RANK,device=x.device,dtype=x.dtype)
        noise=(.03+F.softplus(self.log_damping))
        gram=xt@x/x.shape[-2]
        rhs=xt@y/x.shape[-2]
        if mode=="direct_moment":
            # The matched passive path receives the learned signed moment and same damping.
            weights=rhs/(gram.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None]+noise)
        else:
            weights=torch.linalg.solve(gram+noise*eye,rhs)
            if mode=="ridge_detached":
                weights=weights.detach()
        return weights

    def support_validation(self,s,error):
        atoms=self.basis(self.descriptor(s)).tanh()
        fitted=self.adaptive(atoms[:,:,:4],error[:,:,:4],"ridge_signed")
        state=self.project(atoms[:,:,4:],fitted)
        return (error[:,:,4:]-state)*UNIT,error[:,:,4:]*UNIT

    @staticmethod
    def project(atom,state):
        local=untile(state,*atom.shape[-2:])
        return torch.einsum("ncthw,ncuhw->nuthw",atom,local)

    def forward(self,q,forecast,s,outcome,mode):
        context=self.current(torch.cat((q,forecast),dim=1))
        motion=self.descriptor(s)
        src=self.basis(motion).tanh()
        live=(self.basis(self.descriptor(q))+self.query(context)).tanh()
        beta=self.adaptive(src,outcome,mode)
        adaptive=self.project(live,beta)
        keys,values=self.observed(torch.cat((s,outcome.asinh()),dim=1)).split((4,6),dim=1)
        logits=(torch.einsum("ncthw,ncshw->ntshw",self.attention(context),keys)*.5).softmax(2)
        passive=torch.einsum("ntshw,ncshw->ncthw",logits,values)
        raw=self.decoder(torch.cat((context,passive,live,adaptive.asinh(),
                                     adaptive.square().clamp_max(5),q[:,10:12],
                                     forecast[:,-2:]),dim=1))
        return UNIT*F.interpolate(raw,size=(20,32,64),mode="trilinear",align_corners=False),adaptive,beta
