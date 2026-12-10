"""Matched objective contrast using proper scores of prespecified physical field projections."""
import argparse
import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from fit_state import device, probability
from fit_transport import prepare
from queries import ROOT as OLD
from coupled_fit import validate
from coupled_model import ROOT, CoupledGenerator, MixedPrior


SHAPES=((2,4,8),(4,8,8),(10,8,16),(5,16,8))
COEFFICIENTS=(.5,1/6,1/6,1/6)


def values(a,s,shape,offset):
    # a may contain one truth or multiple generated fields.
    slices=tuple(slice(o,None) for o in offset)
    a=a[(...,)+slices]
    s=s[(...,)+slices]
    flat=a.flatten(0,1)
    def pool(x,op):
        return op(x,kernel_size=shape,stride=shape)
    avg=pool(flat,F.avg_pool3d).unflatten(0,a.shape[:2])
    high=pool(flat.abs(),F.max_pool3d).unflatten(0,a.shape[:2])
    norm=pool(s.square(),F.avg_pool3d).sqrt()
    def delta(axis):
        # Both conditional scales go into the difference's unit.
        left,right=[slice(None)]*avg.ndim,[slice(None)]*avg.ndim
        left[axis]=slice(None,-1)
        right[axis]=slice(1,None)
        left,right=tuple(left),tuple(right)
        return (avg[right]-avg[left])/(norm[None][right].square()+norm[None][left].square()).sqrt()
    # When time geometry has a single group after cropping, use zero time offset (caller).
    return [avg/norm,delta(-1),delta(-3),high/norm]


def calc_units(tr):
    _,s,t,rows=tr
    p=torch.tensor(probability(rows),device=s.device,dtype=s.dtype)
    units=[]
    for shape in SHAPES:
        buf=[]
        for j in range(0,len(s),12):
            sl=slice(j,j+12)
            vs=values((s[sl]*t[sl])[None],s[sl],shape,(0,0,0))
            buf.append(torch.stack([v[0].abs().flatten(1).mean(1) for v in vs],1))
        units.append(p@torch.cat(buf))
    return torch.stack(units)


def fair_crps(draws,target):
    k=len(draws)
    sorted_values=draws.sort(0).values
    weights=(2*torch.arange(1,k+1,device=draws.device)-k-1).reshape((k,)+(1,)*target.ndim)
    return (draws-target).abs().mean(0)-(weights*sorted_values).sum(0)/(k*(k-1))


def fit(arm,seed,steps,prior,tr,va,unit,units):
    torch.manual_seed(seed)
    net=CoupledGenerator(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.0001)
    z,s,t,rows=tr
    rng=np.random.default_rng(seed)
    idx=rng.choice(len(z),(steps,4),p=probability(rows))
    phase=rng.integers(0,4096,size=(steps,3))
    gen=torch.Generator(device='cuda').manual_seed(1732+seed)
    best=float('inf')
    key=f'coupled_{arm}_{seed}'
    start=time.perf_counter()
    with (ROOT/f'{key}_training.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','seconds','lr','train_score','mean_score','space_difference','time_difference','peak_score','gradient','source_Q1','source_Q2','source_Q3','source_nll'])
        for i in range(steps+1):
            valid=['']*4
            if i%200==0 or i==steps:
                scores,nll=validate(net,prior,va,unit)
                valid=[*scores,nll]
                avg=np.mean(scores)
                if avg<best:
                    best=avg
                    torch.save(dict(weights=net.state_dict(),arm=arm,seed=seed,step=i,source_q123=avg),ROOT/f'{key}_best.pt')
                print(key,i,'q123',round(avg,6),'nll',round(nll,6),'seconds',round(time.perf_counter()-start,1),flush=True)
            train=['']*6
            lr=.0004 if i<1200 else .0001
            if i<steps:
                ix=idx[i]
                si=i%len(SHAPES)
                shape=SHAPES[si]
                offset=tuple(int(v)%size for v,size in zip(phase[i],shape))
                if shape[0]==10:offset=(0,*offset[1:])
                noise=prior.sample(s[ix],4,gen)
                draws=net.sample(z[ix],s[ix],noise)
                vv=values(torch.cat(((s[ix]*t[ix])[None],draws),0),s[ix],shape,offset)
                scores=torch.stack([fair_crps(v[1:],v[0]).mean() for v in vv])/units[si]
                loss=(scores*scores.new_tensor(COEFFICIENTS)).sum()
                opt.param_groups[0]['lr']=lr
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                if not torch.isfinite(grad):raise ValueError(grad)
                opt.step()
                train=[loss.item(),*scores.tolist(),grad.item()]
            writer.writerow([i,time.perf_counter()-start,lr,*train,*valid])
            if i%200==0:f.flush()
    torch.save(dict(weights=net.state_dict(),arm=arm,seed=seed,step=steps),ROOT/f'{key}_last.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['haarscore','pixelscore'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--steps',type=int,default=2400)
    a=p.parse_args()
    device()
    prior=MixedPrior()
    tr,va=prepare('fit',prior.law),prepare('source_selection',prior.law)
    unit=torch.load(OLD/'audit_scalar.pt',map_location='cuda')['query_unit']
    units=calc_units(tr)
    (ROOT/'coupled_score_units.json').write_text(json.dumps(dict(shapes=SHAPES,weights=COEFFICIENTS,units=units.tolist()),indent=2))
    for arm in a.arms:
        for seed in a.seeds:fit(arm,seed,a.steps,prior,tr,va,unit,units)
