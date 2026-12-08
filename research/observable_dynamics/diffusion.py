"""Read intermediate clean estimates from the same four-step backbone call as CL."""
import sys
import torch
from research.temporal_residual.spectral import partition, transform, coefficient, frequencies
from research.temporal_residual.conditional import invert
from .common import Native, Forecast, WEIGHTS, panel, tape


def blocks(x):
    return x.unflatten(2,(5,4)).mean(3)


def view(h,b,p,d,early,late,arm):
    a=h[:,:,-1:]
    fixed=[blocks(h-a),blocks(b-a),blocks(d),blocks(p-b-d)]
    if arm=="diffusion-tape": extra=[blocks(early),blocks(late)]
    else:
        # Same number of ordered contrasts from the measured and issued windows.
        extra=[x[:,:,3::4]-x[:,:,::4] for x in (h,b)]
    return transform(torch.cat(fixed+extra,2))


class Diffusion:
    def __init__(self,arm,seed,native):
        self.arm=arm
        self.native=native
        self.base=Forecast("tile16_phase",seed,native)
        self.w=torch.load(WEIGHTS/f"{arm}-{seed}.pt",map_location="cuda")[partition("directional","cuda")]

    def issue(self,h,b=None):
        base,early,late=tape(self.native,h)
        if b is not None: torch.testing.assert_close(base,b,rtol=1e-4,atol=5e-6)
        from research.temporal_residual.data import correction
        d=correction(self.base.simple,h,base)
        p=base+d+self.base.head(h,base,d)
        return p+invert(view(h,base,p,d,early,late,self.arm)@self.w,p),base


@torch.inference_mode()
def train(seed):
    from research.temporal_residual.data import correction
    base=Forecast("tile16_phase",seed,Native())
    h,b,y,_=panel("fit")
    g=partition("directional","cuda")
    mul=1+(~frequencies("cuda")[3]).double()
    sums={}
    for x,bc,t in zip(h.split(8),b.split(8),y.split(8)):
        n,early,late=tape(base.native,x)
        torch.testing.assert_close(n,bc,rtol=1e-4,atol=5e-6)
        d=correction(base.simple,x,n)
        p=n+d+base.head(x,n,d)
        for arm in ("diffusion-tape","diffusion-control"):
            z=torch.cat([view(x,n,p,d,early,late,arm),transform(t-p)],-1)
            if arm not in sums: sums[arm]=[]
            for k in range(16):
                v=(z[g==k].cdouble()*mul[g==k,None,None].sqrt()).flatten(0,1)
                gram=v.mH@v
                if len(sums[arm])<=k: sums[arm].append(gram)
                else: sums[arm][k]+=gram
    for arm,stats in sums.items():
        gram=torch.stack(stats)
        w=coefficient(gram[:,:-40,:-40],gram[:,:-40,-40:],None,.05,0,"predictable")
        torch.save(w.cfloat().cpu(),WEIGHTS/f"{arm}-{seed}.pt")
        print(arm,seed,flush=True)


if __name__=="__main__":
    for seed in map(int,sys.argv[1:]): train(seed)
