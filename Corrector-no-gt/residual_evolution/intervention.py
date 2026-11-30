"""Equal-mean, equal-energy interventions on the signed part of a conditionally propagated increment."""
import argparse
import json
import pandas as pd
import torch
from flow import Native, fields
from spatial_subspace.common import Background, batches
from spatial_subspace.patches import patches, field, decompose
from .core import OUT, WEIGHTS, head
from .propagate import ModalMemory, stage
from .position import Location

AXES=(2,3,4)
ARMS=('plus','minus','shuffle','energy','fixed','shared','early','late')


def residualize(z,p):
    z=z-z.mean(2,keepdim=True)
    p=p-p.mean(2,keepdim=True)
    coeff=(z*p).sum(AXES,keepdim=True)/p.square().sum(AXES,keepdim=True).clamp_min(1e-20)
    return z-coeff*p


def equal_norm(z,reference):
    n=z.square().sum(AXES,keepdim=True).sqrt()
    return z*reference.square().sum(AXES,keepdim=True).sqrt()/n.clamp_min(1e-14)


class Intervention:
    def __init__(self,arm,seed,coeff=None):
        self.arm=arm;self.net=head('A',seed)
        self.scales=json.loads((WEIGHTS/f'distill_{seed}.json').read_text())
        self.gains=torch.load(WEIGHTS/f'directional_{seed}.pt').cuda() if coeff is None else coeff
        self.prior=Location(seed).prior if arm=='fixed' else None
    def initialize(self,x,mu,horizon):
        self.memory=ModalMemory(x,mu,horizon)
    def components(self,x,h,b,t,mu,c):
        center=c+self.scales[stage(t)]*(self.net(x,h,b,t,mu,c)-c)
        p=b+center
        f=self.memory.sequence('ordered',h,t);r=self.memory.sequence('reversed',h,t)
        odd=(f-r)*.5
        d=residualize(odd,p)
        return center,p,odd,d
    def effect(self,p,odd,d,t):
        a=self.arm
        if a=='minus':d=-d
        if a=='shuffle':
            d=equal_norm(residualize(odd[:,:,self.memory.perm],p),d)
        if a in ('fixed','shared'):
            m=patches(odd)
            if a=='fixed':q=self.prior[stage(t)]
            else:
                gram=(m.transpose(-1,-2)@m).mean(1,keepdim=True)
                q=decompose(gram)[1][...,-4:]
            replacement=field((m@q)@q.transpose(-1,-2))
            d=equal_norm(residualize(replacement,p),d)
        g=self.gains[stage(t)].view(1,2,1,1,1)
        d=d*g
        if a=='energy':
            pc=p-p.mean(2,keepdim=True)
            d=equal_norm(pc,pc+d)-pc
        if (a=='early' and t!=0) or (a=='late' and t==0):
            return torch.zeros_like(p)
        return d
    def __call__(self,x,h,b,t,mu,c):
        center,p,odd,d=self.components(x,h,b,t,mu,c)
        return center+self.effect(p,odd,d,t)


@torch.no_grad()
def train(seed):
    bg,native=Background(),Native()
    policy=Intervention('plus',seed,torch.zeros(3,2,device='cuda'))
    data=[]
    for rows,x in batches('train',[20,240],200):
        mu=bg.memory(x,[v['group'] for v in rows]);data.append((x,mu,fields(rows,20,200)))
    sums=torch.zeros(3,2,2,device='cuda',dtype=torch.float64)
    for _ in range(2):
        for x,mu,y in data:
            policy.initialize(x,mu,200);h=x
            for t in range(0,200,20):
                b=native(h);c=bg.correction(x,h,b,t,mu)
                center,p,odd,d=policy.components(x,h,b,t,mu,c)
                e=y[:,:,t:t+20]-p
                sums[stage(t),:,0]+=(d*e).double().sum((0,2,3,4))
                sums[stage(t),:,1]+=d.double().square().sum((0,2,3,4))
                h=(p+policy.effect(p,odd,d,t)).contiguous()
        policy.gains=(sums[...,0]/sums[...,1].clamp_min(1e-18)).float()
    torch.save(policy.gains.cpu(),WEIGHTS/f'directional_{seed}.pt')


@torch.no_grad()
def probe(seed):
    native,bg,policy=Native(),Background(),Intervention('plus',seed)
    rows_out=[]
    for rows,x in batches('development',[400,40],400):
        mu=bg.memory(x);policy.initialize(x,mu,400);h=x
        released=[]
        for t in range(0,400,20):
            b=native(h);c=bg.correction(x,h,b,t,mu)
            center,p,odd,d=policy.components(x,h,b,t,mu,c)
            delta=policy.effect(p,odd,d,t)
            released.append((b,c,p,delta))
            h=(p+delta).contiguous()
        y=fields(rows,20,400)
        active=x.var(2,unbiased=False).sum(1)
        active=active>=active.flatten(1).quantile(.75,dim=1)[:,None,None]
        for j,(b,c,p,d) in enumerate(released):
            t=j*20
            target=y[:,:,t:t+20]
            pc=p-p.mean(2,keepdim=True)
            yp=p+d;ym=p-d
            assert (d.mean(2)).abs().max()<1e-6
            assert torch.allclose((pc+d).square().mean(AXES),(pc-d).square().mean(AXES),atol=1e-11,rtol=3e-5)
            for region,mask in [('all',torch.ones_like(active)),('active',active),('other',~active)]:
                w=mask[:,None,None]
                err=lambda v:((v-target).square()*w).sum((1,3,4))/(2*mask.sum((1,2))[:,None])
                for lo in [0,5,10,15]:
                    vals=torch.stack([err(v)[:,lo:lo+5].mean(1) for v in (yp,ym,p)],1).cpu().numpy()
                    for row,(plus,minus,center) in zip(rows,vals):
                        rows_out.append(dict(file=row['file'],group=row['group'],start=row['start'],first=t+1,
                                             lead=lo+1,region=region,seed=seed,plus=plus,minus=minus,center=center))
    pd.DataFrame(rows_out).to_csv(OUT/f'directional_common_{seed}.csv.gz',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True)
    for seed in p.parse_args().seeds:
        train(seed)
        probe(seed)
