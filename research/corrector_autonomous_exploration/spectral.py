"""Single-head complex ridge regression tied across signed spatial frequency bands."""
from time import perf_counter
import numpy as np
import torch
from research.corrector_residual_feedback.data import write_tensor
from research.corrector_window_study.data import tensor_sha
from .common import CACHE, OUT, ROOT, atomic_json, cohort_ids, development, groups, read_json, register, save_csv, sha, study, subset
from .training import metrics

METHODS=('BandRidge','BandNoHistory','PooledRidge')


def partition(device,pooled=False):
    ky=torch.fft.fftfreq(32,device=device)[:,None]
    kx=torch.fft.rfftfreq(64,device=device)[None,:]
    radius=(ky.square()+kx.square()).sqrt()
    # At the real FFT edge kx=0 or Nyquist, conjugate partners require
    # conjugate coefficients. Treat them uniformly in a separate real bank.
    bands=1+(radius>=.10).long()*2+(radius>=.25).long()*2+(ky<0).long()
    bands[:,0]=0
    bands[:,-1]=0
    if pooled:
        bands.zero_()
    return bands


def transform(x,p,h):
    t=torch.arange(20,device=x.device,dtype=x.dtype)+.5
    order=torch.arange(6,device=x.device,dtype=x.dtype)
    basis=torch.cos(torch.pi/20*t[:,None]*order[None,:])*(2/20)**.5
    basis[:,0]*=.5**.5
    short=torch.einsum('bcthw,tk->bckhw',x-x[:,:,-1:],basis)
    signal=torch.cat((h.to(x.dtype),p-x[:,:,-1:],short),dim=2)
    return torch.fft.rfft2(signal,norm='ortho').permute(0,1,3,4,2).contiguous()


def accumulate(data,ids):
    dim=46
    A=torch.zeros((7,dim,dim),dtype=torch.complex128,device=data.x.device)
    B=torch.zeros((7,dim,20),dtype=A.dtype,device=A.device)
    band=partition(A.device)
    # Parseval multiplicity for the single-sided real FFT.
    counts=groups([data.cases[i] for i in ids])
    frequencies=torch.ones_like(band,dtype=torch.float64)*2
    frequencies[:,0]=frequencies[:,-1]=1
    for ix in torch.tensor(ids).split(16):
        x,p,h=data.x[ix],data.p[ix],data.x[ix]-data.previous_p[ix]
        z=transform(x,p,h).to(A.dtype)
        y=torch.fft.rfft2(data.y[ix]-p,norm='ortho').permute(0,1,3,4,2).to(A.dtype)
        trajectory=torch.tensor([1/len(counts[data.cases[i]['file']]) for i in ix],device=A.device)
        for b in range(7):
            mask=band==b
            scale=(trajectory[:,None,None,None]*frequencies[mask][None,None,:,None]).sqrt()
            features=(z[:,:,mask]*scale).reshape(-1,dim)
            target=(y[:,:,mask]*scale).reshape(-1,20)
            A[b]+=features.mH@features
            B[b]+=features.mH@target
    return A,B


def solve(A,B,arm):
    A,B=A.clone(),B.clone()
    if arm=='PooledRidge':
        A,B=A.sum(0,keepdim=True),B.sum(0,keepdim=True)
    if arm=='BandNoHistory':
        A,B=A[:,20:,20:],B[:,20:]
    # Even edge bank or pooled real map preserves rFFT conjugacy exactly.
    A[0]=A[0].real.clone().to(A.dtype)
    B[0]=B[0].real.clone().to(B.dtype)
    diag=A.diagonal(dim1=-2,dim2=-1).real.clamp_min(1e-20)
    coeff=torch.linalg.solve(A+.001*torch.diag_embed(diag),B)
    err=(torch.bmm(A+.001*torch.diag_embed(diag),coeff)-B).abs().amax()/B.abs().amax()
    assert float(err)<1e-10 and torch.isfinite(coeff).all()
    return coeff.to(torch.complex64)


def forward(x,p,h,arm,weights):
    z=transform(x,p,h)
    if arm=='BandNoHistory':
        z=z[...,20:]
    bands=partition(x.device,arm=='PooledRidge')
    y=torch.empty((*z.shape[:-1],20),dtype=z.dtype,device=z.device)
    for b,coef in enumerate(weights):
        mask=bands==b
        y[:,:,mask]=z[:,:,mask]@coef
    return torch.fft.irfft2(y.permute(0,1,4,2,3),s=x.shape[-2:],norm='ortho')


def forecast(data,arm,weights,h=None):
    h=data.x-data.previous_p if h is None else h
    return torch.cat([forward(x,p,h0,arm,weights) for x,p,h0 in zip(data.x.split(12),data.p.split(12),h.split(12))])


def fit_scope(data,scope,arms):
    start=perf_counter()
    A,B=accumulate(data,list(range(len(data.cases))))
    rows={}
    for arm in arms:
        w=solve(A,B,arm)
        path=OUT/'checkpoints'/f'{scope}_{arm}.pt'
        write_tensor(path,w.cpu())
        rows[arm]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),step=0,solver='closed_form_ridge',
                       real_parameters=int(w[0].numel()+2*w[1:].numel()),
                       training_tracks=sorted(groups(data.cases)),windows=len(data.cases))
    torch.cuda.synchronize()
    atomic_json(OUT/f'spectral_{scope}.json',dict(models=rows,seconds=perf_counter()-start))
    return rows


def screen():
    assert not (OUT/'FROZEN.json').exists()
    register()
    subj=study()
    data=subj.get('train')[0]
    _,ext=development(subj)
    dev=subset(ext,cohort_ids(ext.cases))
    del ext
    begin=perf_counter()
    A,B=accumulate(data,list(range(len(data.cases))))
    # Initial 72-window diagnostic; final published parameters are explicitly
    # solved again on all 822 if BandRidge passes screening.
    rows=[]
    for arm in METHODS:
        w=solve(A,B,arm)
        outpath=OUT/'checkpoints'/f'rapid_{arm}.pt'
        write_tensor(outpath,w.cpu())
        summary,tracks=metrics(dev,forecast(dev,arm,w))
        rows.append(dict(arm=arm,**summary,tracks=tracks,path=str(outpath.relative_to(ROOT)),sha256=sha(outpath)))
        print('RAPID',arm,summary,flush=True)
    atomic_json(OUT/'spectral_screening.json',dict(rows=rows,seconds=perf_counter()-begin))
    save_csv('spectral_screening_tracks.csv',[dict(arm=r['arm'],file=f,mse=y) for r in rows for f,y in r['tracks'].items()])


if __name__=='__main__':
    screen()
