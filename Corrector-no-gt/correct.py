"""Local linear temporal readouts. Fits use signed physical residuals, including self rollouts."""
import argparse
import math
import torch
import torch.nn.functional as F

from flow import ROOT, Native, blocks, cases, fields, zero


def lowpass(field):
    img = field.reshape(-1,1,*field.shape[-2:])
    return F.avg_pool2d(F.pad(img,(2,2,2,2),mode='replicate'),5,1).reshape_as(field)


def modes(field):
    n = field.size(2)
    times = torch.arange(n,device=field.device,dtype=field.dtype) + .5
    orders = torch.arange(1,4,device=field.device,dtype=field.dtype)
    basis = (orders[:,None]*times[None,:]*(math.pi/n)).cos() * (math.sqrt(2)/n)
    return torch.einsum('kt,bctyx->bckyx',basis,field)


def design(arm, initial, history, base):
    """Returns B,C,T,H,W,F. Frame arm exposes only the given lead of the native release."""
    same_block = arm in ('joint','current','shared','pooled')
    xmean = history.mean(2,keepdim=True)
    center = base.mean(2,keepdim=True) if same_block else base
    slow = [xmean - center]
    fast = list(modes(history).split(1,dim=2))
    if arm != 'current':
        imean = initial.mean(2,keepdim=True)
        slow += [imean - center, lowpass(imean)-imean]
        fast += list(modes(initial).split(1,dim=2))
    if same_block and arm != 'shared':
        fast += [base - center]
        if arm != 'pooled':
            fast += list(modes(base).split(1,dim=2))
    fs = slow + fast
    feats = []
    for f in fs:
        feats.extend([f.expand_as(base),lowpass(f).expand_as(base)])
    return torch.stack(feats,dim=-1)


def stage(t):
    return 0 if t==0 else (1 if t<60 else 2)


class Readout:
    def __init__(self,arm,weights):
        self.arm,self.weights=arm,weights

    def __call__(self,initial,history,base,t):
        f=design(self.arm,initial,history,base)
        w=self.weights[stage(t)]
        return torch.einsum('bctyxf,ctf->bctyx',f,w)


def sufficient(f,r,shared,seed):
    # Uniform spatial subsampling, after filtering. Same positions across all leads and arms.
    n,c,t,h,w,k=f.shape
    g=torch.Generator(device=f.device).manual_seed(seed)
    ix=torch.randperm(h*w,generator=g,device=f.device)[:256]
    z=f.flatten(3,4)[:,:,:,ix].permute(1,2,0,3,4).reshape(c,t,-1,k).double()
    y=r.flatten(3,4)[:,:,:,ix].permute(1,2,0,3).reshape(c,t,-1,1).double()
    gram=z.transpose(-1,-2)@z
    rhs=z.transpose(-1,-2)@y
    if shared:
        gram=gram.sum(1,keepdim=True)
        rhs=rhs.sum(1,keepdim=True)
    return gram,rhs


def fit(arm,stride,seed,native):
    data=cases('train',[20,240],200)
    stats={}
    action=zero
    for rnd in range(2):
        for i in range(0,len(data),6):
            rows=data[i:i+6]
            init=fields(rows,0,20)
            y=fields(rows,20,200)
            for t,h,b,q in blocks(native,init,200,stride,action):
                f=design(arm,init,h,b)
                gram,rhs=sufficient(f,y[:,:,t:t+stride]-b,arm=='shared',seed+100*i+t)
                s=stage(t)
                if s not in stats:
                    stats[s]=[gram,rhs]
                else:
                    stats[s][0]+=gram
                    stats[s][1]+=rhs
        weights=[]
        for s in range(3):
            gram,rhs=stats[s]
            ridge=gram.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(1e-12)*.002
            eye=torch.eye(gram.size(-1),device=gram.device,dtype=gram.dtype)
            weights.append(torch.linalg.solve(gram+ridge[...,None,None]*eye,rhs).squeeze(-1).float().expand(-1,stride,-1).contiguous())
        action=Readout(arm,torch.stack(weights))
        dest=ROOT/'models'/f'{arm}_s{stride}_seed{seed}_r{rnd}.pt'
        torch.save(action.weights.cpu(),dest)
        print(dest.name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',default=['frame','shared','joint','current','pooled'])
    parser.add_argument('--stride',type=int,default=20)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    with torch.no_grad():
        native=Native()
        for arm in args.arms:
            fit(arm,args.stride,args.seed,native)
