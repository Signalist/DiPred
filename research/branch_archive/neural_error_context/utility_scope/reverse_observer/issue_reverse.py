"""One 20-frame issue from physical X, with a genuinely native-free history refit."""
import argparse
import numpy as np
import torch
from issued import HERE,Library
from train_repair import load_reverse,kind
from observer_field import Repair,prepared,output
from ordinary import net as ordinary_net
from state_data import acquire,unpack,UNIT
from fit_state import device
from issue import Issue
ORDINARY=('affine','direct')
ARMS=('signed','power','library','mismatch','persistence','raw','history','affine','direct')

def read(track,arm,seed=42,steps=1200):
    m=ordinary_net(arm) if arm in ORDINARY else Repair(arm)
    obj=torch.load(HERE/f'{track}_{arm}_{seed}_{steps}.pt',map_location='cpu')
    assert obj['track']==track and obj['arm']==arm and obj['seed']==seed and obj['budget']==steps
    m.load_state_dict(obj['weights']);return m.cuda().eval().requires_grad_(False)
class ReverseIssue:
    def __init__(self,track='expanded',arm='signed',seed=42,steps=1200):
        device();self.arm=arm;self.n=read(track,arm,seed,steps)
        self.observer=None if arm in ORDINARY else load_reverse(track)
        self.library=Library(arm=='history')
        self.native=None if arm=='history' else Issue('strong')
    @torch.no_grad()
    def from_fields(self,x,fields):
        if self.arm in ORDINARY:return self.n(x,fields)
        return output(self.n,*prepared(x,fields,self.observer,kind(self.arm)))
    @torch.no_grad()
    def __call__(self,x):
        if x.ndim==4:x=x[None]
        if x.shape[1:]!=(2,20,32,64):raise ValueError('Physical x must have [N,2,20,32,64] shape.')
        if self.native is None:z=self.library(x)
        else:
            b,f,_,calls=acquire(self.native.native,x.contiguous());assert calls==4*len(x)
            v=b+UNIT*unpack(self.native.direct((f-self.native.norm['mean'])/self.native.norm['scale'])[0])
            z=self.library(x,b,v)
        return self.from_fields(x,z)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--track',default='expanded');p.add_argument('--arm',default='signed');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();x=torch.as_tensor(np.load(a.input,allow_pickle=False),dtype=torch.float32,device='cuda')
    np.save(a.output,ReverseIssue(a.track,a.arm,a.seed)(x).cpu().numpy())
