"""Replay signed cohorts in scratch and independently reconstruct the selected head."""
import argparse
import csv
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as nnf

from . import common


def independent_features(x,p,prior,norm,scale,k):
    # NumPy order is channels,time,space. Solve each window's normal equations
    # without calling the training or deployment feature code.
    h=x.astype(np.float64)-prior.astype(np.float64)
    kslot=np.einsum('ij,cjhw->cihw',k,h).astype('float32')
    steps=np.diff(x.astype('float64'),axis=1).transpose(1,0,2,3).reshape(19,-1)
    train=np.stack([steps[t-6:t][::-1].T for t in range(6,19)]).reshape(-1,6)
    future=steps[6:].reshape(-1)
    gram=train.T@train
    coeff=np.linalg.solve(gram+1e-4*np.eye(6)*max(np.trace(gram)/6,1e-24),train.T@future)
    poly=np.r_[1.,-coeff]
    radius=max(1.,np.abs(np.roots(poly)).max())
    coeff=coeff/radius**np.arange(1,7)
    memory=[v.copy() for v in steps[-6:]]
    for _ in range(20):
        memory.append(coeff@np.stack(memory[-6:][::-1]))
    variation=np.cumsum(memory[-20:],axis=0).reshape(20,2,32,64).transpose(1,0,2,3).astype('float32')
    z=(x-norm['mean'])/norm['std']
    zlast=np.broadcast_to(z[:,-1:],z.shape)
    endpoint=x[:,-1:]-p+variation
    return np.concatenate((z,zlast,(p-norm['mean'])/norm['std'],(h/scale).astype('float32'),
                           kslot/scale,endpoint/scale),axis=0)


def independent_head(field,weight,scale):
    value=torch.from_numpy(field[None]).double()
    for l in (0,2,4):
        value=nnf.conv3d(value,weight[f'{l}.weight'].double(),weight[f'{l}.bias'].double(),padding=1)
        if l!=4:
            value=value*torch.sigmoid(value)
    return value[0]*scale


@torch.inference_mode()
def check_pipeline(s,source):
    from .evaluation import main_data
    from .selection import get_output
    f=common.read_json(source/'FROZEN.json')
    k=np.array(common.read_json(source/'transfer.json')['matrix'],dtype=np.float64)
    meta=f['models']['DelayTransfer']
    weight=torch.load(common.ROOT/meta['path'],map_location='cpu',weights_only=True)
    norm={k:v.cpu().numpy()[0] for k,v in s.norm.items()}
    proofs=[]
    trace=[]
    train=s.get('train')[0]
    a,b=np.zeros((20,20)),np.zeros((20,20))
    for ids in common.groups(train.cases).values():
        for j in ids:
            def vec(v):
                return v.cpu().numpy().transpose(1,0,2,3).reshape(20,-1).astype('float64')
            h=vec(train.x[j]-train.previous_p[j])
            y=vec(train.y[j]-train.p[j])
            a+=h@h.T/len(ids)
            b+=y@h.T/len(ids)
    ridge=.01*a.trace()/20
    ideal=np.linalg.solve(a+np.eye(20)*ridge,b.T).T
    # torch's FP32 identity materializes the registered ridge constant in FP32.
    independent_k=np.linalg.solve(a+np.eye(20)*float(np.float32(ridge)),b.T).T
    kernel_error=float(np.abs(k-independent_k).max())
    print('KERNEL',kernel_error,'FP64 ridge difference',float(np.abs(ideal-k).max()),flush=True)
    assert kernel_error<1e-9,kernel_error
    for scope,ds in main_data(s):
        if scope not in ('development_extended','historical_unique'):
            continue
        if not trace:
            backbone=s.triplets.source.backbone
            def observe(_,args):
                if len(trace)%4==0:
                    assert not torch.count_nonzero(args[0])
                assert len(args[0])==1
                trace.append(int(args[1].item()))
            hook=backbone.net.register_forward_pre_hook(observe)
            try:
                release_error=[]
                for x,p in ((ds.previous_x[:1],ds.previous_p[:1]),(ds.x[:1],ds.p[:1])):
                    n=s.norm
                    issued=backbone.rollout((x-n['mean'])/n['std'],seed=500000,sign=0)*n['std']+n['mean']
                    release_error.append(float((issued-p).abs().max()))
            finally:
                hook.remove()
            assert trace==[99,66,33,0]*2 and max(release_error)<2e-6
        ids=[v[len(v)//2] for v in common.groups(ds.cases).values()]
        subset=common.subset(ds,ids)
        ref=get_output('DelayTransfer',meta,s,subset,s.scale,torch.from_numpy(k).to(ds.x.device))
        for i,case in enumerate(subset.cases):
            x,p,h=(v[i].cpu().numpy() for v in (subset.x,subset.p,subset.previous_p))
            features=independent_features(x,p,h,norm,s.scale,independent_k)
            output=independent_head(features,weight,s.scale)
            err=float((output-ref[i].cpu().double()).abs().max())
            mse=float((torch.from_numpy(p).double()+output-subset.y[i].cpu().double()).square().mean())
            orig=float((subset.p[i].double()+ref[i].double()-subset.y[i].double()).square().mean())
            assert err<2e-5 and abs(mse-orig)<5e-9,(case,err,mse,orig)
            proofs.append(dict(split=scope,file=case['file'],start=case['start'],max_field_difference=err,
                               independent_cpu_mse=mse,gpu_mse=orig))
    return dict(training_kernel_max_error=kernel_error,double_ridge_sensitivity=float(np.abs(ideal-k).max()),cpu_forward=proofs,actual_denoising=trace,
                zero_initial_each_path=True,recomputed_native_max_difference=release_error)


def run(keep=False):
    original=common.OUT
    begin=perf_counter()
    with TemporaryDirectory(dir=common.ROOT/'.cache',prefix='exploration_replay_') as tmp:
        scratch=Path(tmp)
        common.OUT=scratch/'results'
        common.CACHE=scratch
        copytree(original,common.OUT)
        from . import evaluation
        evaluation.evaluate()
        errors={}
        for name,key in [('scores','mse'),('leads','mse'),('trajectories','mse'),('contrasts','pct'),('history_interventions','pct')]:
            before=common.read_csv(original/(name+'.csv'))
            after=common.read_csv(common.OUT/(name+'.csv'))
            assert len(before)==len(after)
            keys=['split','arm']+[k for k in ('control','trajectory','lead','intervention') if k in before[0]]
            ix=lambda r:tuple(r[k] for k in keys)
            v,w=({ix(r):float(r[key]) for r in rows} for rows in (before,after))
            assert set(v)==set(w) and len(v)==len(before)
            errors[name]=max(abs(value-w[k]) for k,value in v.items())
            assert errors[name]<1e-7
        evidence=check_pipeline(common.study(),original)
        record=dict(freeze_sha256=common.sha(original/'FROZEN.json'),elapsed_seconds=perf_counter()-begin,
                    aggregate_replay_errors=errors,**evidence)
    if keep:
        common.atomic_json(original/'independent_replay.json',record)
    print('REPLAY VERIFIED',errors,'field max',max(p['max_field_difference'] for p in evidence['cpu_forward']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--record',action='store_true')
    run(p.parse_args().record)
