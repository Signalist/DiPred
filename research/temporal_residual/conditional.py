"""Learn history-conditioned complex temporal maps using source-only physical MSE."""
import sys

import pandas as pd
import torch
from reliability.backbone import configure
from .data import OUT, panel, correction, simple, write, read
from .screen import MODELS
from .spectral import coefficient, design, frequencies, partition, transform, fit, moments

ARMS=("speed","amplitude","phase","conditioned","conditioned_no_d","conditioned_swap")


def gates(h,kind):
    # Phase and coherence derive from within-history, temporally centered coefficients.
    # The forecast is supervised in full: none of these descriptors specifies an output.
    q=transform(h-h.mean(2,keepdim=True)).reshape(-1,len(h),2,20)
    energy=q.abs().square().mean((2,3)).clamp_min(1e-12)
    left,right=q[:,:,:,:-1],q[:,:,:,1:]
    cross=(left.conj()*right).mean((2,3))
    norm=(left.abs().square().mean((2,3))*right.abs().square().mean((2,3))).clamp_min(1e-24).sqrt()
    phase=cross/norm
    speed=(h[:,0].mean((1,2,3))/.15-1).clamp(-2,2)[None,:,None]
    amplitude=(torch.log1p(energy/.0001)/3-1).clamp(-2,3)[:,:,None]
    phase=phase[:,:,None]
    if kind=="speed": return [speed]
    if kind=="amplitude": return [amplitude]
    if kind=="phase": return [phase.real,phase.imag]
    if kind=="envelope": return [speed,amplitude]
    if kind=="orderless":
        # Channel anisotropy and concentration across observed frames are invariant to frame order.
        channel=q.abs().square().mean(3)
        balance=(channel[:,:,0]-channel[:,:,1])/(channel.sum(2)+1e-12)
        concentration=q.abs().square().mean(2).amax(2)/(energy+1e-12)
        return [speed,amplitude,balance[:,:,None],concentration.clamp_max(10)[:,:,None]/3-1]
    return [speed,amplitude,phase.real,phase.imag]


def inputs(h,b,d,kind,intervention=None):
    a=design(h,b,d)
    if kind=="conditioned_no_d": a=a[:,:,:78]
    gs=gates(h.flip(2) if intervention=="reverse" else h,kind)
    if kind=="conditioned_swap" or intervention=="swap":
        gs=[g.roll(1,1) for g in gs]
    if intervention=="ungate":
        gs=[torch.zeros_like(g) for g in gs]
    return torch.cat([a]+[a*g for g in gs],dim=2)


def invert(pred,b):
    keep=frequencies(b.device)[2]
    spec=pred.new_zeros(len(b),40,32,33)
    spec[:,:,keep]=pred.permute(1,2,0)
    for k in (0,32):
        spec[:,:,17:,k]=spec[:,:,1:16,k].flip(2).conj()
    return torch.fft.irfft2(spec,s=(32,64),norm="ortho").reshape_as(b)


class Conditional:
    def __init__(self,ck,device="cuda"):
        self.w=ck["w"].to(device)
        self.group=ck["groups"].to(device)
        self.kind=ck["kind"]

    def __call__(self,h,b,d,intervention=None):
        a=inputs(h,b,d,self.kind,intervention)
        return invert(a@self.w[self.group],b)


def fit_conditional(data,spec,kind,groups):
    h,b,y,_=data
    sums=[]
    mul=1+(~frequencies(h.device)[3]).double()
    for x,p,t in zip(h.split(24),b.split(24),y.split(24)):
        d=correction(spec,x,p)
        a=inputs(x,p,d,kind)
        joint=torch.cat((a,transform(t-(p+d))),2)
        for j in range(int(groups.max())+1):
            mask=groups==j
            u=(joint[mask].to(torch.complex128)*mul[mask,None,None].sqrt()).flatten(0,1)
            if len(sums)<=j:
                sums.append(u.mH@u)
            else:
                sums[j].addmm_(u.mH,u)
    gram=torch.stack(sums)
    return dict(w=coefficient(gram[:,:-40,:-40],gram[:,:-40,-40:],None,.02,0,"predictable").cfloat().cpu(),
                kind=kind,groups=groups.cpu())


@torch.no_grad()
def measure(net,p,spec,mode=None):
    h,b,y,_=p
    total=[]
    for x,v,t in zip(h.split(12),b.split(12),y.split(12)):
        d=correction(spec,x,v)
        s=v+d+net(x,v,d,mode)
        total.extend((s-t).square().mean((1,2,3,4)).tolist())
    return sum(total)/len(total)


@torch.no_grad()
def run(seed):
    spec=simple(seed)
    source,val=panel("fit"),panel("calibration")
    groups=partition("shell","cuda")
    rec=[]
    for kind in ARMS:
        ck=fit_conditional(source,spec,kind,groups)
        torch.save(ck,MODELS/f"{kind}-{seed}.pt")
        net=Conditional(ck)
        for intervention in ([None,"reverse","ungate","swap"] if kind=="conditioned" else [None]):
            rec.append(dict(kind=kind,intervention=intervention or "none",mse=measure(net,val,spec,intervention)))
        pd.DataFrame(rec).to_csv(OUT/f"conditional-{seed}.csv",index=False)
        print(seed,kind,rec[-1],flush=True)
    # Exactly match the selected shell sizes, number of groups and degrees of freedom.
    random_groups=groups[torch.randperm(len(groups),generator=torch.Generator().manual_seed(4501))]
    from .spectral import grouped
    st=moments(source,spec)
    mul=1+(~frequencies("cuda")[3]).double()
    xx,xy=[grouped(v,random_groups,mul) for v in (st.xx,st.xy)]
    ck=fit(st,kind="shell",rank=0,lam=.02)
    ck["w"]=coefficient(xx,xy,None,.02,0,"predictable").cfloat().cpu()
    ck["groups"]=random_groups.cpu()
    torch.save(ck,MODELS/f"random_shell-{seed}.pt")


if __name__=="__main__":
    configure()
    for seed in map(int,sys.argv[1:]):
        run(seed)
