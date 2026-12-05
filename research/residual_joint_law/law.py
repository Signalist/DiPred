"""Conditional Gaussian law. Axis factors operate on a 64 by 1280 matrix."""
import math
from pathlib import Path
import torch
from common import UNIT
from context_net import saved,predict
ROOT=Path(__file__).resolve().parent
DIMS=(2,20,32,64)
SHIFTS={'t1':(0,1,0,0),'t4':(0,4,0,0),'x1':(0,0,0,1),'x4':(0,0,0,4),'y1':(0,0,1,0),'uv':(1,0,0,0),'tx+':(0,1,0,2),'tx-':(0,1,0,-2)}
def patch(x):
    return x[...,0,15:20,12:20,28:36]

def paired_slices(delta):
    left=tuple(slice(max(-d,0),n-max(d,0)) for d,n in zip(delta,DIMS))
    right=tuple(slice(max(d,0),n-max(-d,0)) for d,n in zip(delta,DIMS))
    return left,right

def matrix(x):
    return x.transpose(-3,-2).reshape(*x.shape[:-4],64,1280)

def field(x):
    return x.reshape(*x.shape[:-2],2,32,20,64).transpose(-3,-2)

def corr(stat):
    inv=stat.diag().clamp_min(1e-20).rsqrt()
    mat=stat*inv[:,None]*inv
    return .95*mat+.05*torch.eye(len(mat),device=mat.device)

class Law:
    def __init__(self,arm='joint',split='all'):
        self.arm=arm
        self.params=torch.load(ROOT/f'law_{split}.pt',map_location='cuda')
        self.scale_head=saved('risk','Lwide',42)
        a=self.params
        if arm=='joint':
            self.cy,self.tx=a['cy'],a['tx']
        elif arm=='separable':
            self.cy,self.tx=torch.kron(a['c'],a['y']),torch.kron(a['t'],a['x'])
        elif arm=='independent':
            self.cy,self.tx=[torch.eye(n,device='cuda') for n in (64,1280)]
        else:raise ValueError(arm)
        self.chol=[torch.linalg.cholesky(k) for k in (self.cy,self.tx)]
        Cy=torch.arange(64,device='cuda').reshape(2,1,32,1).expand(DIMS)
        Tx=torch.arange(1280,device='cuda').reshape(1,20,1,64).expand(DIMS)
        self.rhos={}
        for label,delta in SHIFTS.items():
            i,j=paired_slices(delta)
            self.rhos[label]=self.cy[Cy[i],Cy[j]]*self.tx[Tx[i],Tx[j]]
        ci=torch.arange(12,20,device='cuda')
        ti=(64*torch.arange(15,20,device='cuda')[:,None]+torch.arange(28,36,device='cuda')).flatten()
        self.reg=[self.cy[ci[:,None],ci],self.tx[ti[:,None],ti]]

    def scale(self,z):
        return predict(self.scale_head,z,'risk').clamp_min(.0002)*self.params['cal']

    def region_std(self,s):
        w=patch(s).transpose(-3,-2).reshape(-1,8,40)/320
        return ((self.reg[0]@w@self.reg[1])*w).sum((-1,-2)).clamp_min(0).sqrt()

    def sample(self,s,n,generator):
        noise=torch.randn((n,len(s),64,1280),device=s.device,generator=generator)
        if self.arm!='independent':
            noise=self.chol[0]@noise@self.chol[1].T
        return s*field(noise)

def gaussian(y,s):
    z=y/s.clamp_min(1e-12)
    phi=torch.exp(-.5*z.square())/math.sqrt(2*math.pi)
    return y*torch.erf(z/math.sqrt(2))+s*(2*phi-1/math.sqrt(math.pi))

def pin(y,q):
    err=y-q
    return torch.maximum(.95*err,-.05*err)
