"""Simple prefix-only regression and offline polarity checks against future scores."""
import torch
from history import local_pool

def two_forecast(x):
    m=x.mean(2,keepdim=True);delta=x[:,:,-1:]-m
    dots=[];energies=[];risks=[]
    for cut in (10,12):
        obs=x[:,:,:cut];prefix=obs.mean(2,keepdim=True);d=obs[:,:,-1:]-prefix
        err=x[:,:,cut:cut+8]-prefix
        dots.append(torch.stack([(d*err[:,:,a:b]).mean(2) for a,b in ((0,2),(2,5),(5,8))],2))
        energies.append(d.square());risks.append((err.square()-(err-d).square()).mean((1,2,3,4)))
    dot=local_pool(torch.stack(dots).mean(0))
    energy=local_pool(torch.stack(energies).mean(0))
    # Shrink local coefficients towards a global coefficient estimated solely within this example.
    gl=energy.mean((-2,-1),keepdim=True)
    gain=(dot+.05*dot.mean((-2,-1),keepdim=True))/(energy+.05*gl+1e-12)
    idx=torch.tensor([0]*2+[1]*3+[2]*15,device=x.device)
    gain=gain.index_select(2,idx)
    return m+gain*delta,torch.stack(risks).mean(0),gain.mean((1,2,3,4))
