"""Check whether two oscillatory coordinates identifiable at initialization keep phase."""
import math
import torch
from flow import RESULTS, cases, fields, table


def bank(x, times, frequency):
    a = times[None, :] * frequency[:, None] * (2 * math.pi)
    return torch.stack((torch.ones_like(a), a.cos(), a.sin()), dim=2)


def harmonic(initial, times):
    # Frequencies come from the fixed grid, selected by out-of-initialization-tail prediction.
    z = initial.transpose(1,2).flatten(2).double()
    time = torch.arange(-19,1,device=z.device,dtype=z.dtype)
    freq = 1 / torch.linspace(6,50,89,dtype=z.dtype,device=z.device)
    design = bank(z,time,freq)
    w = torch.linalg.pinv(design[:,:15])
    coeff = torch.einsum('fkt,btp->bfkp',w,z[:,:15])
    tail = torch.einsum('ftk,bfkp->bftp',design[:,15:],coeff)
    loss = (tail-z[:,None,15:]).square().mean((2,3))
    choice = loss.argmin(1)
    transform = torch.linalg.pinv(design[choice])
    coeff = transform @ z
    b = bank(z,times.to(z),freq[choice])
    pred = (b @ coeff).reshape(len(z),len(times),2,32,64).transpose(1,2)
    return pred.float(), freq[choice]


def run():
    rows = []
    for split in ['train','development']:
        for case in cases(split,[200] if split=='train' else [400],200):
            x=fields([case],0,20)
            y=fields([case],20,200)
            pred,f=harmonic(x,torch.arange(1,201,device=x.device))
            for t in [0,20,80,180]:
                q=pred[:,:,t:t+20]
                target=y[:,:,t:t+20]
                a=q-q.mean(2,keepdim=True)
                b=target-target.mean(2,keepdim=True)
                dot=(a*b).sum()
                rows.append(dict(split=split,file=case['file'],t=t,period=float(1/f),corr=float(dot/(a.norm()*b.norm())),
                    delta_mse_vs_same_mean=float((a.square()-2*a*b).mean()),
                    temporal_power_ratio=float(a.square().mean()/b.square().mean())))
    table(RESULTS/'harmonic_probe.csv',rows)


if __name__=='__main__':
    run()
