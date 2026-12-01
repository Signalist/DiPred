"""Frequency-banded space-time response of the signed error to legal forecast discrepancies."""
import argparse
import math
import time
import torch
from .data import ROOT, Episodes,groups
from .model import System,phase
from .metrics import record,save
from wake_audit.evaluate import configure


class Bands:
    def __init__(self):
        ky=torch.fft.fftfreq(32,device='cuda')*32;kx=torch.arange(33,device='cuda',dtype=ky.dtype)
        y,x=torch.meshgrid(ky,kx,indexing='ij')
        # Pool neighboring modes by wavelength and direction. The mean spatial mode is separate.
        radius=torch.sqrt((2*y).square()+x.square())
        ring=torch.bucketize(radius.contiguous(),torch.tensor([3.,7.,15.,28.],device=x.device))
        theta=torch.atan2(2*y,x).add(math.pi/2)
        direction=(theta/(math.pi/4)).long().clamp(0,3)
        self.index=torch.where(radius==0,0,1+4*ring+direction).flatten()
        self.selections=[(self.index==i).nonzero().flatten() for i in range(21)]
        t=torch.arange(20,device=x.device)+.5
        self.dct=torch.cos(math.pi*torch.arange(5,device=x.device)[:,None]*t/20)
        self.dct[1:]*=math.sqrt(2)
        self.history=self.dct[:4]
        self.levels=self.dct[:1]

    def coeff(self,z,basis):
        # B,C,T,Y,X -> B,C,M,Y,X. Residuals keep their sign at every stage.
        return torch.einsum('bctyx,mt->bcmyx',z,basis)/20

    def spec(self,z):
        return torch.fft.rfft2(z.float(),norm='ortho').flatten(-2).movedim(-1,1).flatten(2)

    def target(self,y):
        return self.spec(self.coeff(y,self.dct))

    def features(self,x,h,b,r,center,mode):
        cm=center.mean(2,keepdim=True)
        values=[a.mean(2,keepdim=True)-cm for a in (x,h,b,r)]
        # All arms retain the same full-resolution center. Only the compact temporal inputs change.
        for a in (x,h,b,r):
            if mode=='unordered': a=a.sort(2).values
            elif mode=='reverse': a=a.flip(2)
            values.append(self.coeff(a-a.mean(2,keepdim=True),self.history[1:]))
        return self.spec(torch.cat(values,2))

    def invert(self,z):
        a=z.transpose(1,2).reshape(len(z),2,len(self.dct),32,33)
        field=torch.fft.irfft2(a,s=(32,64),norm='ortho')
        return torch.einsum('bcmyx,mt->bctyx',field,self.dct)

    def issue(self,features,weights,arm):
        w=weights[self.index]
        if arm=='real_only':w=w.real.to(w.dtype)
        pred=torch.einsum('bfk,fkl->bfl',features,w)
        if arm=='level':
            pred=pred.reshape(len(pred),-1,2,5).clone();pred[:,:,:,1:]=0;pred=pred.flatten(2)
        if arm=='ac':
            pred=pred.reshape(len(pred),-1,2,5).clone();pred[:,:,:,0]=0;pred=pred.flatten(2)
        return self.invert(pred)


class Stats:
    def __init__(self,bands):
        self.bands=bands;self.x=torch.zeros(4,21,32,32,device='cuda',dtype=torch.complex128)
        self.y=torch.zeros(4,21,32,10,device='cuda',dtype=torch.complex128)

    def add(self,j,f,y):
        # Float accumulation inside one batch, double across batches. Repeated frequencies
        # share a response, but are never counted as independent conditions in scoring.
        for i,idx in enumerate(self.bands.selections):
            if len(idx)==0:continue
            a=f.index_select(1,idx).reshape(-1,32);v=y.index_select(1,idx).reshape(-1,10)
            self.x[j,i]+=a.H@a
            self.y[j,i]+=a.H@v

    def solve(self,mode):
        cov=self.x;cross=self.y
        if mode=='real_fit':cov=cov.real.to(cov.dtype);cross=cross.real.to(cross.dtype)
        s=cov.diagonal(dim1=-2,dim2=-1).real.clamp_min(0).sqrt()
        # A relative scale floor regularizes modes with vanishing response, including the null reference trend.
        s=torch.maximum(s,.02*s.amax(-1,keepdim=True)).clamp_min(1.e-8)
        c=cov/(s[...,None]*s[...,None,:])
        c.diagonal(dim1=-2,dim2=-1).add_(.10)
        return (torch.linalg.solve(c,cross/s[...,None])/s[...,None]).to(torch.complex64)


def path(d,mode,seed):
    return ROOT/'weights'/f'response_{d}_{mode}_{seed}.pt'


def forward_base(sys,x,h,ref,t,layout):
    b=sys.base(h);r=ref[:,:,t:t+20]
    if layout=='native':center=b
    elif sys.domain=='dipred':center=sys.center(x,h,b,r,t)
    else:center=(b+r)*.5
    return b,r,center


@torch.inference_mode()
def fit(d,arm,seed,layout):
    start=time.perf_counter();data=Episodes(d,'fit');rows=data.cases(400,'fit',seed)
    sys=System(d);bands=Bands();weights=None
    for epoch in range(3):
        stats=Stats(bands)
        for batch in groups(rows,8):
            a=data.load(batch,400);x=a[:,:,:20].contiguous();h=x
            excl=[r['group' if d=='dipred' else 'file'] for r in batch]
            ref=sys.reference(x,400,excl)
            norm=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-7)
            for t in range(0,400,20):
                j=phase(t);b,r,p=forward_base(sys,x,h,ref,t,layout)
                f=bands.features(x/norm,h/norm,b/norm,r/norm,p/norm,arm)
                y=bands.target((a[:,:,20+t:40+t]-p)/norm)
                stats.add(j,f,y)
                h=(p if weights is None else p+norm*bands.issue(f,weights[j],arm)).contiguous()
        w=stats.solve(arm)
        # Mixed on-policy statistics keep older visited histories represented.
        if epoch==0:past=stats
        else:
            past.x+=stats.x;past.y+=stats.y;w=past.solve(arm)
        weights=w
        dest=path(d,layout+'_'+arm,seed)
        torch.save(dict(weights=w.cpu(),epoch=epoch,arm=arm,domain=d,layout=layout,seed=seed,
                        train_seconds=time.perf_counter()-start),dest if epoch==2 else dest.with_suffix(f'.r{epoch}.pt'))
        print('response fit',d,arm,epoch,round(time.perf_counter()-start,1),flush=True)


@torch.inference_mode()
def score(d,arms,seed,layout,role,H):
    data=Episodes(d,role);rows=data.cases(H,role,seed);sys=System(d);bands=Bands();out=[]
    for arm in arms:
        choice=arm if arm in ('unordered','real_fit') else 'ordered'
        dest=path(d,layout+'_'+choice,seed)
        if arm=='first':dest=dest.with_suffix('.r0.pt')
        weights=torch.load(dest,map_location='cuda')['weights']
        for batch in groups(rows,6):
            a=data.load(batch,H);x=a[:,:,:20].contiguous();h=x;ref=sys.reference(x,H)
            s=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-7)
            for t in range(0,H,20):
                b,r,p=forward_base(sys,x,h,ref,t,layout)
                f=bands.features(x/s,h/s,b/s,r/s,p/s,arm)
                h=(p+s*bands.issue(f,weights[phase(t)],arm)).contiguous()
                record(out,d,seed,role,'spectral_'+layout+'_'+arm,batch,t,h,a[:,:,20+t:40+t])
        print('response score',d,layout,arm,flush=True)
    save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('domain');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--layout',choices=('native','center'),default='center');p.add_argument('--role',default='dev')
    p.add_argument('--horizon',type=int,default=400);p.add_argument('--arms',nargs='+',default=['ordered','unordered','real_fit'])
    a=p.parse_args();configure('cuda')
    if a.task=='fit':
        for arm in a.arms:fit(a.domain,arm,a.seed,a.layout)
    else:score(a.domain,a.arms,a.seed,a.layout,a.role,a.horizon)
