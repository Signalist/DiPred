"""Source-only mean, scale, and signed directional readout with autonomous training histories."""
import argparse
import json
import numpy as np
import torch
from residual_evolution.intervention import residualize, equal_norm
from residual_evolution.propagate import ModalMemory,stage
from . import backbone
from .io_data import WEIGHTS, RESULTS, SEEDS, train_cache

ARMS=('native','mean','scale','center','plus','minus','energy','shuffle','early','late')


def features(b,mu):
    avg=b.mean(2,keepdim=True)
    return mu-avg,b-avg


class Corrector:
    def __init__(self,coeff):
        self.coeff=coeff

    def begin(self,x,horizon):
        self.mu=x.mean(2,keepdim=True)
        self.modal=ModalMemory(x,self.mu,horizon)

    def components(self,b,h,t,arm):
        coeff=self.coeff[stage(t)]
        m,a=features(b,self.mu)
        p=b+coeff[0][None,:,None,None,None]*m+coeff[1][None,:,None,None,None]*a
        if arm=='native':
            return b
        if arm=='mean':
            return b+coeff[0][None,:,None,None,None]*m
        if arm=='scale':
            return b+coeff[1][None,:,None,None,None]*a
        if arm=='center':
            return p
        f=self.modal.sequence('ordered',h,t)
        r=self.modal.sequence('reversed',h,t)
        odd=.5*(f-r)
        d=residualize(odd,p)
        return p,odd,d

    def issue(self,b,h,t,arm):
        out=self.components(b,h,t,arm)
        if isinstance(out,torch.Tensor):
            return out
        p,odd,d=out
        g=self.coeff[stage(t),2][None,:,None,None,None]
        if arm=='shuffle':
            d=equal_norm(residualize(odd[:,:,self.modal.perm],p),d)
        d=d*g
        if arm=='energy':
            pc=p-p.mean(2,keepdim=True)
            return p+(equal_norm(pc,pc+d)-pc)
        if (arm=='early' and t>0) or (arm=='late' and t==0):
            return p
        return p-d if arm=='minus' else p+d


def filename(domain,seed):
    return WEIGHTS/f'correction_{domain}_{seed}.json'


def load(domain,seed):
    return Corrector(torch.tensor(json.loads(filename(domain,seed).read_text())['coefficients'],device='cuda'))


@torch.no_grad()
def fit(domain,seed,data):
    model=backbone.load(domain,seed)
    coeff=torch.zeros(3,3,2,device='cuda')
    history=[]
    # Separate center and signed fits, then revisit the autonomous signed trajectories.
    for pass_id in range(3):
        moments=torch.zeros(3,3,2,2,dtype=torch.float64,device='cuda')
        for block in data.split(8):
            x=block[:,:,:20];h=x
            corr=Corrector(coeff)
            corr.begin(x,200)
            norm=x.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).clamp_min(1e-10)
            for t in range(0,200,20):
                b=model(h)
                y=block[:,:,20+t:40+t]
                m,a=features(b,corr.mu)
                p,odd,d=corr.components(b,h,t,'plus')
                # Mean and centered features are orthogonal over the window.
                for j,(z,e) in enumerate([(m,(y-b).mean(2,keepdim=True)),(a,y-b),(d,y-p)]):
                    prod=((z*e/norm).double().mean((2,3,4))).sum(0)
                    var=((z.square()/norm).double().mean((2,3,4))).sum(0)
                    moments[stage(t),j,:,0]+=prod
                    moments[stage(t),j,:,1]+=var
                h=p+coeff[stage(t),2][None,:,None,None,None]*d
        fitted=(moments[...,0]/moments[...,1].clamp_min(1e-14)).float()
        fitted[:,0].clamp_(0,1)
        fitted[:,1:].clamp_(-1,1)
        if pass_id==0:
            coeff[:,:2]=fitted[:,:2]
        else:
            coeff[:,2]=fitted[:,2]
        history.append(coeff.tolist())
    filename(domain,seed).write_text(json.dumps(dict(domain=domain,seed=seed,passes=history,coefficients=coeff.tolist()),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--domains',nargs='+',default=['naca','cylinder'])
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=p.parse_args()
    for domain in args.domains:
        data=torch.from_numpy(np.array(train_cache(domain))).cuda().flatten(0,1)
        for seed in args.seeds:
            fit(domain,seed,data)
