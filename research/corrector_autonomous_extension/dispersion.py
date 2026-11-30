"""A real-output, observation-conditioned dispersive space-time response."""
from time import perf_counter
import math
import numpy as np
import torch
from research.corrector_autonomous_exploration.spectral import partition
from research.corrector_autonomous_exploration.training import metrics
from research.corrector_residual_feedback.data import write_tensor
from .data import OUT,ROOT,atomic_json,dev,previous,quick,sha,subject,subset

ARMS=('WaveFrame','WaveEuler','WaveNoHistory')


def design(x,p,h,arm):
    mean=x.mean(2,keepdim=True)
    fft=lambda v:torch.fft.rfft2(v,norm='ortho')
    obs=fft(x-mean)
    signal=(obs[:,:,:-1].conj()*obs[:,:,1:]).sum((1,2))
    energy=obs[:,:,:-1].abs().square().sum((1,2))
    theta=torch.angle(signal+.15*energy)
    if arm=='WaveEuler':
        theta=torch.zeros_like(theta)
    def rotation(times):
        phase=theta[:,None,None]*times[None,None,:,None,None]
        return torch.polar(torch.ones_like(phase),phase)
    old=rotation(torch.arange(19,-1,-1,device=x.device))
    new=rotation(-torch.arange(1,21,device=x.device))
    t=torch.arange(20,device=x.device,dtype=x.dtype)+.5
    dct=torch.cos(math.pi/20*t[:,None]*torch.arange(6,device=x.device)[None,:])*math.sqrt(2/20)
    dct[:,0]*=math.sqrt(.5)
    short=torch.einsum('nctyx,tk->nckyx',obs*old,dct.to(obs.dtype))
    z=[fft(p-mean)*new,short]
    if arm!='WaveNoHistory':
        z.insert(0,fft(h.float())*old)
    return torch.cat(z,2).permute(0,1,3,4,2).contiguous(),new


def fit(data,ids,arm):
    n=26 if arm=='WaveNoHistory' else 46
    device=data.p.device
    a=torch.zeros(7,n,n,dtype=torch.complex128,device=device)
    b=torch.zeros(7,n,20,dtype=a.dtype,device=device)
    band=partition(device)
    multiplicity=torch.full_like(band,2,dtype=torch.double)
    multiplicity[:,0]=multiplicity[:,-1]=1
    groups=previous.groups([data.cases[i] for i in ids])
    for ix in torch.tensor(ids).split(12):
        x,p=data.x[ix],data.p[ix]
        z,q=design(x,p,x-data.previous_p[ix],arm)
        y=(torch.fft.rfft2(data.y[ix]-p,norm='ortho')*q).permute(0,1,3,4,2)
        weight=torch.tensor([1/len(groups[data.cases[i]['file']]) for i in ix],device=device)
        for k in range(7):
            m=band==k
            w=(weight[:,None,None,None]*multiplicity[m][None,None,:,None]).sqrt()
            feat=(z[:,:,m]*w).reshape(-1,n)
            target=(y[:,:,m]*w).reshape(-1,20)
            a[k]+=feat.mH@feat
            b[k]+=feat.mH@target
    a[0]=a[0].real.clone().to(a.dtype);b[0]=b[0].real.clone().to(b.dtype)
    gram=a+.001*torch.diag_embed(a.diagonal(dim1=1,dim2=2).real.clamp_min(1e-20))
    w=torch.linalg.solve(gram,b)
    err=float((gram@w-b).abs().amax()/b.abs().amax())
    assert err<1e-9
    return w.to(torch.complex64),err


def forward(x,p,h,arm,weight):
    z,q=design(x,p,h,arm)
    band=partition(x.device)
    out=torch.empty((*z.shape[:-1],20),device=x.device,dtype=z.dtype)
    for k,coef in enumerate(weight):
        m=band==k
        out[:,:,m]=z[:,:,m]@coef
    freq=out.permute(0,1,4,2,3)*q.conj()
    return torch.fft.irfft2(freq,s=x.shape[-2:],norm='ortho')


def forecast(data,arm,w,h=None):
    history=data.x-data.previous_p if h is None else h
    return torch.cat([forward(x,p,t,arm,w) for x,p,t in zip(data.x.split(12),data.p.split(12),history.split(12))])


def run():
    assert not (OUT/'FROZEN.json').exists()
    begin=perf_counter()
    s=subject()
    train=s.get('train')[0]
    _,ex=dev(s)
    rapid=quick(ex)
    files=sorted(previous.groups(train.cases))
    ids=[i for i,c in enumerate(train.cases) if files.index(c['file'])%4!=0]
    held=subset(train,sorted(set(range(len(train.cases)))-set(ids)))
    rows=[]
    for arm in ARMS:
        w,err=fit(train,ids,arm)
        path=OUT/'checkpoints'/f'{arm}_fold0.pt'
        write_tensor(path,w.cpu())
        for sc,d in [('train_fold0',held),('quick_dev72',rapid)]:
            v=forecast(d,arm,w)
            m,tr=metrics(d,v)
            rows.append(dict(arm=arm,split=sc,**m,by_track=tr,path=str(path.relative_to(ROOT)),sha256=sha(path),
                             normal_error=err,parameters=w[0].numel()+2*w[1:].numel()))
            print('WAVE',arm,sc,m['mse'],flush=True)
    atomic_json(OUT/'wave_screening.json',dict(rows=rows,updates=0,training_windows=len(ids),
                train_files=sorted({train.cases[i]['file'] for i in ids}),held_files=sorted(previous.groups(held.cases)),
                seconds=perf_counter()-begin))


if __name__=='__main__':
    run()
