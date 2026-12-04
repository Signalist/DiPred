import time
import numpy as np
import pandas as pd
import torch
from .core import *
from neural import Head
from .train import states,validation

def run(e,seed,method,raw,val,cached,cache_sec):
    path=OUT/f'{method}-{seed}.csv'
    if path.is_file() and (OUT/f'cost-{method}-{seed}.json').is_file() and (OUT/f'{method}-{seed}.pt').is_file():
        return
    h,y=raw; hv,yv=val
    is_corr=method=='corr_refit'
    torch.manual_seed(seed); rng=np.random.default_rng(812+seed)
    net=(Head('nnfree',20) if is_corr else Readout(method.split('_')[0])).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001 if is_corr else .00025,weight_decay=.0001)
    nsteps=800 if is_corr else 128
    checkpoints=range(0,801,100) if is_corr else (0,8,16,32,64,96,128)
    best=float('inf');log=[];t=time.perf_counter();calls=e.native.calls
    data=cached;obs=h;targets=y.flatten(0,1);refresh=0.
    for step in range(nsteps+1):
        if step in checkpoints:
            a,v=validation(e,hv,yv,method,net)
            log.append(dict(step=step,mse=a,fluct=v,elapsed=time.perf_counter()-t))
            if a<best:
                best=a
                torch.save(dict(step=step,model=net.state_dict()),OUT/f'{method}-{seed}.pt')
        if step==nsteps:break
        opt.zero_grad(set_to_none=True)
        if is_corr:
            if step==400:
                ids=np.concatenate([8*i+rng.choice(8,2,replace=False) for i in range(len(h)//8)])
                obs=h[ids];targets=y[ids].flatten(0,1);data,refresh=states(e,obs,method,net)
                for g in opt.param_groups:g['lr']=.0004
            ix=torch.as_tensor(rng.integers(len(targets),size=16),device='cuda')
            hist,b=[v[ix] for v in data[:2]]
            p=b+net(obs[ix//10],hist,b,(ix%10)*20)
            (((p-targets[ix])/.02).square().mean()).backward()
        else:
            ids=rng.choice(len(h),4,replace=False)
            x=h[ids];hist=x
            for j in range(10):
                with torch.no_grad():
                    b,f=e.local(hist);age=x.new_full((len(x),),j/9)
                    m=e.mean(x,hist,b,f,age,*e.spec[2:])[0]
                p=f+m+net(x,hist,b,f,m,age,*e.spec[2:])
                (((p-y[ids,j])/.02).square().mean()/10).backward()
                hist=p.detach()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
    pd.DataFrame(log).to_csv(path,index=False)
    write_json(OUT/f'cost-{method}-{seed}.json',dict(parameters=sum(p.numel() for p in net.parameters()),
        arm_seconds=time.perf_counter()-t,arm_native_batch_calls=e.native.calls-calls,common_seconds=cache_sec if is_corr else 0,
        validation_checks=len(log),updates=nsteps,minibatch_windows=12800 if is_corr else 5120,
        common_physical_window_exposures=len(h)*10 if is_corr else 0,own_rollout_window_exposures=820 if is_corr else 5120,
        validation_window_exposures=len(hv)*10*len(log),common_native_batch_calls=410 if is_corr else 0,own_refresh_seconds=refresh))
    print(seed,method,best,flush=True)

def main():
    configure()
    fr=get('fit');vr=get('selection');raw=(fr[0].cuda(),fr[2].cuda());val=(vr[0].cuda(),vr[2].cuda())
    for seed in SEEDS:
        e=Engine(seed);d,sec=states(e,raw[0],'mean318')
        for k in ('corr_refit','free_fresh','split_fresh'):run(e,seed,k,raw,val,d,sec)
        del d
    scores={};fluct={}
    for k in ('free','split','mean','free_fresh','split_fresh','corr_refit'):
        fits=[pd.read_csv(OUT/f'{k}-{s}.csv') for s in SEEDS]
        scores[k]=np.mean([v.mse.min() for v in fits])
        fluct[k]=np.mean([v.loc[v.mse.idxmin(),'fluct'] for v in fits])
    for k,file in [('mean318','trajectory_direct'),('detach318','trajectory_direct_detach'),('archived_direct','direct_common_closed')]:
        dat=[np.load(LONG/'leads'/f'selection-20-{file}-{s}.npz') for s in SEEDS]
        scores[k]=np.mean([d['mse'].mean(dtype='d') for d in dat])
        fluct[k]=np.mean([d['error_fluct'].mean(dtype='d') for d in dat])
    free=min(('free','free_fresh'),key=scores.get);split=min(('split','split_fresh'),key=scores.get)
    strongest=min((free,'corr_refit','archived_direct'),key=scores.get)
    baseline=min((strongest,'mean','mean318','detach318'),key=scores.get)
    passed=scores[split]<.98*scores[strongest] and scores[split]<scores[baseline] and fluct[split]<fluct[strongest]
    weights={p.name:digest(p) for p in sorted(OUT.glob('*.pt'))}
    write_json(OUT/'final-lock.json',dict(weights=weights,protocol=digest(HERE/'protocol.json'),extra_protocol=digest(HERE/'control-protocol.json'),
        scores=scores,fluct=fluct,free=free,split=split,strong_direct=strongest,selected=split if passed else baseline,passed=bool(passed)))
if __name__=='__main__':main()
