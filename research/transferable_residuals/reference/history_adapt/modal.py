"""Affine delay-coordinate DMD; all issue-specific coefficients fitted inside X."""
import torch
from torch.nn import functional as F
from history import features,experts,stable_ar,HistoryForecast,local_pool

NAMES=('mean','last','level_ar','global4','global7','tile4')

def fit_modes(x,ranks,horizon):
    b,c,t,h,w=x.shape
    mu=x.mean(2,keepdim=True)
    scale=((x-mu).square().mean((2,3,4),keepdim=True)+1e-15).sqrt()
    flat=((x-mu)/scale).transpose(1,2).flatten(2).double()
    lifted=torch.cat((flat[:,:-1],flat[:,1:]),2)
    offset=lifted.mean(1,keepdim=True)
    centered=lifted-offset
    gram=centered @ centered.transpose(-2,-1)
    vals,vec=torch.linalg.eigh(gram)
    out=[]
    for rank in ranks:
        r=min(rank,t-3)
        sv=vals[:,-r:].clamp_min(1e-12).sqrt()
        basis=(vec[:,:,-r:].transpose(1,2) @ centered)/sv[:,:,None]
        coords=centered @ basis.transpose(1,2)
        pre=coords[:,:-1];post=coords[:,1:]
        pmean=pre.mean(1,keepdim=True);qmean=post.mean(1,keepdim=True)
        z=pre-pmean
        g=z.transpose(1,2)@z
        reg=.005*g.diagonal(dim1=-2,dim2=-1).mean(1).clamp_min(1e-12)
        a=torch.linalg.solve(g+reg[:,None,None]*torch.eye(r,device=x.device), z.transpose(1,2)@(post-qmean))
        rho=torch.linalg.eigvals(a).abs().amax(1).clamp_min(1.)
        a=a/rho[:,None,None]
        future=[];curr=coords[:,-1:]
        for _ in range(horizon):
            curr=(curr-pmean)@a+qmean
            future.append(curr)
        fitted=(torch.cat(future,1) @ basis[:,:,c*h*w:]+offset[:,:,c*h*w:]).float()
        out.append(mu+scale*fitted.reshape(b,horizon,c,h,w).transpose(1,2))
    return out


def modal_bank(x,horizon=20):
    b,c,t,h,w=x.shape;m=x.mean(2,keepdim=True);last=x[:,:,-1:]
    global4,global7=fit_modes(x,(4,7),horizon)
    # Nine overlapping causal fits cover the grid with equal, partition-normalised weights.
    kh,kw=h//2,w//2;sh,sw=kh//2,kw//2
    patches=x.unfold(3,kh,sh).unfold(4,kw,sw)
    ny,nx=patches.shape[3:5]
    tiled=patches.permute(0,3,4,1,2,5,6).reshape(b*ny*nx,c,t,kh,kw)
    tiled=fit_modes(tiled,(4,),horizon)[0].reshape(b,ny*nx,c,horizon,kh,kw)
    cols=tiled.permute(0,2,3,4,5,1).reshape(b,c*horizon*kh*kw,ny*nx)
    folded=F.fold(cols,(h,w),(kh,kw),stride=(sh,sw))
    n=F.fold(torch.ones((1,kh*kw,ny*nx),device=x.device),(h,w),(kh,kw),stride=(sh,sw))
    local=(folded/n).reshape(b,c,horizon,h,w)
    level=m+stable_ar(x-m,horizon)
    return torch.stack((m.expand_as(level),last.expand_as(level),level,global4,global7,local),2)


def modal_features(x):
    mean=x.mean(2,keepdim=True)
    h=x-mean
    scale=(local_pool(h.square().mean(2))+.02*h.square().mean((2,3,4))[:,:,None,None]+1e-12).sqrt()
    back=[]
    for cut in (10,12):
        p=modal_bank(x[:,:,:cut],8)
        error=(p-x[:,:,None,cut:cut+8]).square()
        back.append(torch.stack([error[:,:,:,a:b].mean(3) for a,b in ((0,2),(2,5),(5,8))],3))
    error=torch.stack(back).mean(0)
    risk=(local_pool(error)+.03*error.mean((-2,-1),keepdim=True))/scale[:,:,None,None].square()
    issued=modal_bank(x)
    return h/scale[:,:,None],scale,mean,(issued-mean[:,:,None])/scale[:,:,None,None],risk.clamp_min(1e-5).log().clamp(-10,10)


class ModalHistory(HistoryForecast):
    def forward(self,x):
        return self.from_features(modal_features(x))

def restore_modal(arm='backtest',seed=42,device='cuda',tag='_modal'):
    from history import ROOT
    m=ModalHistory(arm)
    ck=torch.load(ROOT/f'{arm}_{seed}{tag}.pt',map_location='cpu')
    m.load_state_dict(ck['weights'])
    return m.to(device).eval().requires_grad_(False)
