"""Out-of-family transfer with incompressible, spatially varying shear. The solver is independent of the predictor."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from .core import ROOT, OUT
from .controlled import SPANS, digest, weightfile
from .propagate import Model,stage

ARMS=('native','background','ordered','reversed','shared','diagonal','even','null','parity','paritylock','evenlock')
MODES=np.array([[1,0],[2,1],[3,-2],[4,1],[5,2],[6,-1],[7,2]])
SEAL=OUT/'shear_freeze.json'


class Truth:
    def __init__(self,seed,n,device):
        rng=np.random.default_rng(seed)
        self.vel=rng.uniform(.14,.22,n)*rng.choice([-1,1],n)
        self.cross=rng.uniform(.025,.065,n)*rng.choice([-1,1],n)
        self.shear=rng.uniform(.028,.062,n)
        self.amp=rng.uniform(.0025,.008,(n,2,len(MODES)))
        self.phase=rng.uniform(-np.pi,np.pi,(n,2,len(MODES)))
        self.device=device
        self.y,self.x=torch.meshgrid(torch.arange(32,device=device)*2*torch.pi/32,torch.arange(64,device=device)*2*torch.pi/64,indexing='ij')
    def evaluate(self,indices,times):
        def take(z):return torch.as_tensor(z[indices],device=self.device,dtype=torch.float32)
        t=torch.as_tensor(times,device=self.device,dtype=torch.float32)[None,:,None,None]
        v=take(self.vel)[:,None,None,None];cross=take(self.cross)[:,None,None,None]
        y0=self.y-cross*t
        x0=self.x-v*t-(take(self.shear)[:,None,None,None]/cross)*(y0.cos()-self.y.cos())
        a,p=take(self.amp),take(self.phase)
        field=0.
        for j,(kx,ky) in enumerate(MODES):
            field=field+a[:,:,j,None,None,None]*torch.cos((kx*x0+ky*y0)[:,None]+p[:,:,j,None,None,None])
        return field


class Bulk:
    def __init__(self,device):
        ky,kx=torch.meshgrid(torch.fft.fftfreq(32,device=device)*32,torch.fft.rfftfreq(64,device=device)*64,indexing='ij')
        self.k=torch.stack((kx,ky),-1)
        self.allowed=(kx>0)&(kx<=8)&(ky.abs()<=5)
    def __call__(self,h):
        z=torch.fft.rfft2(h)
        cross=(z[:,:,1:]*z[:,:,:-1].conj()).sum((1,2))[:,self.allowed]
        k=self.k[self.allowed].expand(len(h),-1,-1)
        norm=cross.abs()
        g=k.transpose(1,2)@(norm[:,:,None]*k)
        rhs=k.transpose(1,2)@(norm*cross.angle())[:,:,None]
        v=torch.linalg.solve(g+1e-6*torch.eye(2,device=h.device),rhs)
        frequency=self.k.reshape(1,-1,2)@v
        lam=1j*frequency.reshape(len(h),1,1,32,33)-8e-6*self.k.square().sum(-1)
        time=torch.arange(1,21,device=h.device)[None,None,:,None,None]
        return torch.fft.irfft2(z[:,:,-1:]*torch.exp(time*lam),s=(32,64))


def forecast(arm,weights,x,native,horizon):
    zero=torch.zeros_like(x[:,:,:1])
    policy=Model(arm,weights.to(x))
    policy.initialize(x,zero,horizon)
    h=x
    issued=[]
    for t in range(0,horizon,20):
        b=native(h)
        if arm=='native':h=b
        else:
            f=policy.features(x,h,b,t,zero,torch.zeros_like(b))
            if arm=='background':f[...,2:4]=0
            h=b+torch.einsum('bctyxk,ck->bctyx',f,policy.weights[stage(t)])
        issued.append(h)
    return torch.cat(issued,2)


@torch.no_grad()
def score(label,seed,n,horizon=800,batch=3):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    bank=torch.load(weightfile(71301),map_location='cpu')
    truth=Truth(seed,n,device);native=Bulk(device)
    out=[]
    for j in range(0,n,batch):
        ids=np.arange(j,min(n,j+batch));x=truth.evaluate(ids,range(-19,1))
        paths={}
        for prob in (1.,.5):
            for arm in ARMS:
                paths[prob,arm]=forecast(arm,bank['bulk',prob,arm],x,native,horizon).cpu()
        # Generation of the future takes place after release, including for the twin that reverses at t=0.
        times=np.arange(1,horizon+1)
        pos=truth.evaluate(ids,times).cpu();neg=truth.evaluate(ids,-times).cpu()
        for (prob,arm),pred in paths.items():
            for span,(lo,hi) in SPANS.items():
                if hi>horizon:continue
                v,a,b=(q[:,:,lo:hi].double() for q in (pred,pos,neg));avg=prob*a+(1-prob)*b
                sq=lambda z:z.square().flatten(1).mean(1)
                risk=prob*sq(v-a)+(1-prob)*sq(v-b)
                excess=sq(v-avg);floor=prob*(1-prob)*sq(a-b)
                torch.testing.assert_close(risk,excess+floor,atol=1e-16,rtol=2e-12)
                center=lambda z:(z.unflatten(2,(-1,20))-z.unflatten(2,(-1,20)).mean(3,keepdim=True)).flatten(2,3)
                cv,ca,cb=map(center,(v,a,b))
                cosine=lambda u:(u*cv).flatten(1).mean(1)/(sq(u)*sq(cv)).sqrt().clamp_min(1e-24)
                metrics=torch.stack([risk,excess,floor,prob*sq(cv-ca)+(1-prob)*sq(cv-cb),
                                     prob*cosine(ca)+(1-prob)*cosine(cb)],1)
                for i,row in zip(ids,metrics.tolist()):
                    out.append(dict(track=i,prob=prob,arm=arm,span=span,**dict(zip(['mse','excess','floor','fluct','phase'],row))))
    pd.DataFrame(out).to_csv(OUT/f'shear_{label}.csv.gz',index=False)


def files():
    return {k:digest(ROOT/k) for k in ['shear.py','propagate.py','controlled.py','core.py','weights/controlled.pt']}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','freeze','confirm']);a=p.parse_args()
    torch.set_num_threads(2)
    if a.action=='smoke':score('smoke',601,2,200,1)
    if a.action=='freeze':
        assert (OUT/'shear_smoke.csv.gz').is_file()
        protocol=dict(files=files(),seed=526201,n=24,horizon=800,arms=ARMS,primary='mean200')
        if SEAL.exists():assert json.loads(SEAL.read_text())['files']==protocol['files']
        SEAL.write_text(json.dumps(protocol,indent=2)+'\n')
    if a.action=='confirm':
        seal=json.loads(SEAL.read_text());assert files()==seal['files']
        score('confirm',seal['seed'],seal['n'],seal['horizon'])
