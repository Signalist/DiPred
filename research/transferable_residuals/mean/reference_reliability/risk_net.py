"""Use observed-prefix forecast errors to combine a frozen field and historical estimates."""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
EPS=1.e-12
def pool(x):
    # Patches contain all observed sites, never future labels.
    return F.avg_pool2d(x.flatten(0,-3)[:,None],4,4).reshape(*x.shape[:-2],x.shape[-2]//4,x.shape[-1]//4)
def up(x,shape):
    return F.interpolate(x.flatten(0,-3)[:,None],size=shape,mode='bilinear',align_corners=False).reshape(*x.shape[:-2],*shape)
def ratio(a,b):return ((a-b)/(a+b+EPS)).clamp(-1,1)
def cv_stats(x):
    # Multiple real, positive forecast leads and prefixes. No sample after X is used.
    groups=[]
    for leads in [(1,2,3),(4,6,8)]:
        errors=[]
        for origin in (7,9,11):
            m=x[:,:,:origin].mean(2,keepdim=True)
            delta=x[:,:,origin-1:origin]-m
            truth=x[:,:,torch.tensor([origin-1+h for h in leads],device=x.device)]-m
            errors.append(torch.stack([truth.square().mean(2),(truth-delta).square().mean(2),
                        delta.square().squeeze(2),(truth*delta).mean(2)],2))
        vals=pool(torch.stack(errors).mean(0))
        groups.append(vals)
    return groups

def features(x,q,prior=None):
    m=x.mean(2,keepdim=True);last=x[:,:,-1:];delta=last-m
    short,long=cv_stats(x)
    activity=pool((x-m).square().mean(2))
    if prior is not None:
        short=prior[0][None,:,:,None,None]*activity[:,:,None]
        long=prior[1][None,:,:,None,None]*activity[:,:,None]
    ms,ls,ds,cs=short.unbind(2)
    ml,ll,dl,cl=long.unbind(2)
    inc=pool(x.diff(dim=2).square().mean(2));inc4=pool((x[:,:,4:]-x[:,:,:-4]).square().mean(2))
    r=q-m
    mag=pool(r.square());distance=pool((q-last).square())
    first=pool((q[:,:,0]-last.squeeze(2)).square());qinc=pool(q.diff(dim=2).square().mean(2))
    def broad(t):
        return t[:,:,:,None,None].expand_as(mag) if t.ndim==3 else t[:,:,None].expand_as(mag)
    static=[ratio(ms,ls),ratio(ml,ll),cs/(ds+ms+EPS),cl/(dl+ml+EPS),ratio(ml,ms),
            ratio(inc4,inc),ratio(inc,activity),ratio(inc4,activity),ratio(qinc,inc),ratio(first,inc),ratio(ds,dl)]
    hfeat=[broad(a) for a in static]
    hfeat.extend([ratio(mag,broad(ml)),ratio(distance,broad(ll)),ratio(mag.mean((-1,-2),keepdim=True),
          broad(ml).mean((-1,-2),keepdim=True)).expand_as(mag)])
    t=(torch.arange(20,device=x.device,dtype=x.dtype)+1)/20
    hfeat.append(t[None,None,:,None,None].expand_as(mag))
    feat=torch.stack(hfeat,dim=3)  # B,C,T,F,H/4,W/4
    return feat,(ms,ls,ds,cs,ml,ll,dl,cl),(m,delta,r)

class PrefixRisk(nn.Module):
    def __init__(self,arm,width=24):
        super().__init__();self.arm=arm
        if arm=='population':self.register_buffer('prior',torch.zeros(2,2,4))
        self.gate=nn.Sequential(nn.Conv2d(15,width,1),nn.SiLU(),nn.Conv2d(width,width,1),
                                 nn.SiLU(),nn.Conv2d(width,4,1))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,x,q,details=False):
        f,cv,(m,delta,r)=features(x,q,self.prior if self.arm=='population' else None)
        n,c,t,_,h,w=f.shape
        if self.arm=='global':
            g=self.gate(torch.zeros_like(f.flatten(0,2))).reshape(n,c,t,4,h,w)
        else:
            g=self.gate(f.flatten(0,2)).reshape(n,c,t,4,h,w)
        ga,gb,gc,gd=g.unbind(3)
        ms,ls,ds,cs,ml,ll,dl,cl=cv
        if self.arm in ('free','global'):
            alpha=ga.sigmoid()
            trust=gb.sigmoid()
        else:
            # Each historical covariance contributes in proportion to its sum
            # of squares. A learned prior prevents ill-conditioned division.
            mix=ga.sigmoid();a=lambda v:v[:,:,None]
            den=mix*a(ds)+(1-mix)*a(dl)
            num=mix*a(cs)+(1-mix)*a(cl)
            level=mix*a(ms)+(1-mix)*a(ml)
            prior_weight=(.001+F.softplus(gc-2))*level
            alpha=((num+prior_weight*gd.sigmoid())/(den+prior_weight+EPS)).clamp(0,1)
            # Estimated historical prediction risk. Local disagreement and a
            # learned bounded calibration set the relative odds of trusting q.
            hist_risk=(level-2*alpha*num+alpha.square()*den).clamp_min(EPS)
            d=r-up(alpha,x.shape[-2:])*delta
            discrepancy=pool(d.square())
            log_odds=(hist_risk/(discrepancy+EPS)).clamp_min(1e-9).log()
            power=.5+F.softplus(gc)
            trust=(gb+power*log_odds).sigmoid()
        hist=up(alpha,x.shape[-2:])*delta
        wq=up(trust,x.shape[-2:])
        if self.arm=='history':wq=torch.zeros_like(wq)
        pred=m+torch.lerp(hist,r,wq)
        return (pred,wq,up(alpha,x.shape[-2:])) if details else pred
