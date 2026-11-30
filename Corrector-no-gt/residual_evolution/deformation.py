"""A moving-coordinate check following the failed fixed-basis transfer; independent analytic target."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from .core import ROOT,OUT,WEIGHTS
from .controlled import digest, SPANS, weightfile
from .propagate import stage, ModalMemory
from .shear import Bulk, MODES

SEAL=OUT/'deformation_freeze.json'
ARMS=('background','uniform','ordered','even','reverse','scale','opposite','mixture')


def cohort(seed,n):
    rng=np.random.default_rng(seed)
    theta=np.column_stack([rng.uniform(.14,.22,n)*rng.choice([-1,1],n),
            rng.uniform(-.06,.06,(n,2)),rng.uniform(-.026,.026,(n,2)),
            rng.uniform(.03,.065,n)*rng.choice([-1,1],n)])
    amp=rng.uniform(.0025,.008,(n,2,len(MODES)));phase=rng.uniform(-np.pi,np.pi,(n,2,len(MODES)))
    return theta,amp,phase


def truth(data,times,device):
    theta,amp,phase=(torch.as_tensor(z,device=device,dtype=torch.float64) for z in data)
    y,x=torch.meshgrid(torch.arange(32,device=device,dtype=torch.float64)*2*np.pi/32,
                       torch.arange(64,device=device,dtype=torch.float64)*2*np.pi/64,indexing='ij')
    t=torch.as_tensor(times,device=device,dtype=torch.float64)[None,:,None,None]
    speed=theta[:,5,None,None,None];y0=y-speed*t
    dx=theta[:,0,None,None,None]*t
    for k in (1,2):
        dx=dx+theta[:,2*k-1,None,None,None]*((k*y).sin()-(k*y0).sin())/(k*speed)
        dx=dx+theta[:,2*k,None,None,None]*((k*y0).cos()-(k*y).cos())/(k*speed)
    val=0.
    for m,(kx,ky) in enumerate(MODES):
        val=val+amp[:,:,m,None,None,None]*((kx*(x-dx)+ky*y0)[:,None]+phase[:,:,m,None,None,None]).cos()
    return val.float()


def warp(source,theta,steps):
    n,_,_,ny,nx=source.shape
    kw=dict(device=source.device,dtype=source.dtype)
    time=torch.as_tensor(steps,**kw).reshape(1,-1,1,1)
    y=torch.arange(ny,**kw).view(1,1,ny,1)*(2*np.pi/ny)
    dy=theta[:,5,None,None,None]*time
    dx=theta[:,0,None,None,None]*time
    for k in (1,2):
        mid=k*(y-dy/2)
        weight=time*torch.sinc(k*dy/(2*np.pi))
        dx=dx+weight*(theta[:,2*k-1,None,None,None]*mid.cos()+theta[:,2*k,None,None,None]*mid.sin())
    ky=(torch.fft.fftfreq(ny,**kw)*ny).view(1,1,ny,1)
    kx=(torch.fft.rfftfreq(nx,**kw)*nx).view(1,1,1,-1)
    shifted=torch.fft.ifft(torch.fft.fft(source,dim=-2)*torch.exp(-1j*ky*dy)[:,None],dim=-2).real
    return torch.fft.irfft(torch.fft.rfft(shifted,dim=-1)*torch.exp(-1j*kx*dx)[:,None],n=nx,dim=-1)


def estimate(x):
    d=x.double();n=len(d)
    theta=d.new_zeros(n,6);eye=torch.eye(6,device=x.device,dtype=d.dtype)
    # Only transitions wholly inside the initialization prefix are used.
    for lag in [1,3,7]:
        past=d[:,:,:20-lag:3];future=d[:,:,lag::3]
        for _ in range(3):
            base=warp(past,theta,[lag])
            residual=(future-base).flatten(1)
            jac=torch.stack([((warp(past,theta+eye[j]*1e-5,[lag])-base)/1e-5).flatten(1)
                             for j in range(6)],-1)
            gram=jac.transpose(1,2)@jac
            ridge=gram.diagonal(dim1=-2,dim2=-1).mean(1).clamp_min(1e-12)*1e-6
            step=torch.linalg.solve(gram+ridge[:,None,None]*eye,(jac.transpose(1,2)@residual[:,:,None])).squeeze(-1)
            theta=theta+step.clamp(-.15,.15)
    return theta.to(x)


def phase_paths(x,theta,nsteps):
    # Chunk the physical trajectories to bound peak FFT memory.
    q=x[:,:,-1:]
    out=[]
    for sign in (1,-1):
        parts=[warp(q,theta,sign*torch.arange(t+1,min(t+21,nsteps+1),device=x.device)) for t in range(0,nsteps,20)]
        out.append(torch.cat(parts,2))
    return ((out[0]+out[1])*.5,(out[0]-out[1])*.5)


def release(x,paths,weights,arm,horizon,bgw,expected=None,stats=None):
    native=Bulk(x.device);h=x;out=[]
    ev,odd=paths
    for t in range(0,horizon,20):
        b=native(h);bm=b.mean(2,keepdim=True)
        w=bgw[stage(t)].to(x)
        p=b-w[:,0].view(1,2,1,1,1)*bm+w[:,1].view(1,2,1,1,1)*x.mean(2,keepdim=True)+w[:,4].view(1,2,1,1,1)*(b-bm)
        e,o=ev[:,:,t:t+20],odd[:,:,t:t+20]
        f=torch.stack([e-p,o],-1)
        if stats is not None:
            d=f.reshape(-1,2).double();r=(expected[:,:,t:t+20]-p).reshape(-1,1).double()
            stats[0]+=d.T@d;stats[1]+=d.T@r
        if arm=='background':h=p
        else:
            a,g=weights.to(x)
            v=p+a*(e-p)
            if arm=='even':g=0
            if arm in ('reverse','opposite'):g=-g
            if arm=='scale':
                # Same block norm and mean as the directional forecast, retaining the even center direction.
                centered=v-v.mean(2,keepdim=True);ref=v+g*o;axes=(2,3,4)
                h=ref.mean(2,keepdim=True)+centered*ref.sub(ref.mean(2,keepdim=True)).square().sum(axes,keepdim=True).sqrt()/centered.square().sum(axes,keepdim=True).sqrt().clamp_min(1e-12)
            else:h=v+g*o
        out.append(h);h=h.contiguous()
    return torch.cat(out,2)


@torch.no_grad()
def train():
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    data=cohort(169055,16);base=torch.load(weightfile(71301),map_location='cpu')
    bank={}
    for prob in (1.,.5):
        for geom in ('full','uniform'):
            sums=[torch.zeros((2,2),device=dev,dtype=torch.float64),torch.zeros((2,1),device=dev,dtype=torch.float64)]
            weights=torch.zeros(2,device=dev)
            for _ in range(2):
                for i in range(0,16,4):
                    q=[v[i:i+4] for v in data];x=truth(q,range(-19,1),dev);theta=estimate(x)
                    if geom=='uniform':theta[:,1:5]=0
                    path=phase_paths(x,theta,200)
                    y=prob*truth(q,range(1,201),dev)+(1-prob)*truth(q,range(-1,-201,-1),dev)
                    release(x,path,weights,'mixture',200,base['bulk',prob,'background'],y,sums)
                scale=sums[0].diagonal().clamp_min(1e-12).mean()*1e-5
                weights=torch.linalg.solve(sums[0]+scale*torch.eye(2,device=dev),sums[1])[:,0].float()
            bank[prob,geom]=weights.cpu()
    torch.save(bank,WEIGHTS/'deformation.pt')


@torch.no_grad()
def score(label,seed,n,horizon):
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    ds=cohort(seed,n);base=torch.load(weightfile(71301),map_location='cpu');bank=torch.load(WEIGHTS/'deformation.pt')
    out=[];ceiling=[]
    for i in range(0,n,3):
        q=[v[i:i+3] for v in ds];x=truth(q,range(-19,1),dev);theta=estimate(x)
        uni=theta.clone();uni[:,1:5]=0
        path=phase_paths(x,theta,horizon);flat=phase_paths(x,uni,horizon)
        forecasts={}
        for p in (1.,.5):
            for arm in ARMS:
                # ordered assumes persistent direction, mixture learns the cohort's sign expectation.
                fitp=1. if arm in ('ordered','reverse') else p
                geom='uniform' if arm=='uniform' else 'full'
                forecasts[p,arm]=release(x,flat if geom=='uniform' else path,bank[fitp,geom],arm,horizon,base['bulk',p,'background']).cpu()
        pos=truth(q,range(1,horizon+1),dev);neg=truth(q,range(-1,-horizon-1,-1),dev)
        mem=ModalMemory(x,torch.zeros_like(x[:,:,:1]),horizon)
        for j in [0,180,380,780]:
            if j>=horizon:continue
            z=pos[:,:,j:j+20].transpose(1,2).reshape(len(x),20,-1).double()
            capt=(z@mem.basis).square().sum((1,2))/z.square().sum((1,2))
            for k in range(len(x)):
                ceiling.append(dict(track=i+k,first=j+1,initial_rank8_capture=capt[k].item(),
                                    parameter_rmse=np.mean((theta[k].cpu().numpy()-q[0][k])**2)**.5))
        pos,neg=pos.cpu(),neg.cpu()
        for (p,arm),v in forecasts.items():
            for span,(lo,hi) in SPANS.items():
                if hi>horizon:continue
                f,a,b=[s[:,:,lo:hi].double() for s in (v,pos,neg)]
                sq=lambda g:g.square().flatten(1).mean(1)
                m=p*a+(1-p)*b;r=p*sq(f-a)+(1-p)*sq(f-b);floor=p*(1-p)*sq(a-b)
                torch.testing.assert_close(r,sq(f-m)+floor,rtol=2e-12,atol=1e-15)
                center=lambda z:(z.unflatten(2,(-1,20))-z.unflatten(2,(-1,20)).mean(3,keepdim=True)).flatten(2,3)
                cp,ca,cb=map(center,(f,a,b))
                fl=p*sq(cp-ca)+(1-p)*sq(cp-cb)
                vals=torch.stack([r,sq(f-m),floor,fl],1).numpy()
                for k,val in enumerate(vals):
                    out.append(dict(track=i+k,prob=p,arm=arm,span=span,**dict(zip(['mse','excess','floor','fluct'],val))))
    pd.DataFrame(out).to_csv(OUT/f'deformation_{label}.csv.gz',index=False)
    pd.DataFrame(ceiling).to_csv(OUT/f'deformation_projection_{label}.csv',index=False)


def manifest():
    return {k:digest(ROOT/k) for k in ('deformation.py','shear.py','controlled.py','propagate.py','core.py','weights/controlled.pt','weights/deformation.pt')}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','dev','freeze','confirm']);a=p.parse_args()
    torch.set_num_threads(2)
    if a.action=='train':train()
    if a.action=='dev':score('dev',91409,4,200)
    if a.action=='freeze':
        assert (OUT/'deformation_dev.csv.gz').is_file()
        seal=dict(files=manifest(),seed=312879,n=24,horizon=800,primary='paired MSE over frames 1-200 vs uniform, background, even, scale and reverse')
        if SEAL.exists():assert json.loads(SEAL.read_text())==seal
        SEAL.write_text(json.dumps(seal,indent=2)+'\n')
    if a.action=='confirm':
        s=json.loads(SEAL.read_text());assert s['files']==manifest()
        score('confirm',s['seed'],s['n'],s['horizon'])
