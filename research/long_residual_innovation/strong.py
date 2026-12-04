"""Paired correction of a competitive frozen long direct, using the same full information in both arms."""
import time
import numpy as np
import pandas as pd
import torch
from .core import *
from .train import validation

@torch.no_grad()
def acquire(e,h,kind,net=None):
    data=[[] for _ in range(5)];tic=time.perf_counter()
    for x in h.split(8):
        path=list(e.issue(x,10,kind,net))
        for bank,seq in zip(data[:4],zip(*path)):bank.append(torch.stack(seq,1).flatten(0,1))
        prior=[e.old(x,s,b,f,x.new_full((len(x),),j/9),*e.spec[2:])[0] for j,(s,b,f,_,_) in enumerate(path)]
        data[4].append(torch.stack(prior,1).flatten(0,1))
    torch.cuda.synchronize()
    return [torch.cat(a) for a in data],time.perf_counter()-tic

def run(e,seed,k,raw,val,shared,sec):
    path=OUT/f'{k}-{seed}.csv'
    if path.is_file() and (OUT/f'cost-{k}-{seed}.json').is_file() and (OUT/f'{k}-{seed}.pt').is_file():
        return
    h,y=raw;obs=h;targets=y.flatten(0,1);data=shared
    torch.manual_seed(seed);rng=np.random.default_rng(812+seed)
    net=Readout(k.split('_')[1],40).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    tic=time.perf_counter();calls=e.native.calls;trace=[];best=float('inf')
    for j in range(801):
        if j%100==0:
            a,v=validation(e,*val,k,net)
            trace.append(dict(step=j,mse=a,fluct=v,elapsed=time.perf_counter()-tic))
            if a<best:
                best=a;torch.save(dict(step=j,model=net.state_dict()),OUT/f'{k}-{seed}.pt')
        if j==800:break
        if j==400:
            ids=np.concatenate([8*i+rng.choice(8,2,replace=False) for i in range(len(h)//8)])
            obs=h[ids];targets=y[ids].flatten(0,1);data,sec2=acquire(e,obs,k,net)
            opt.param_groups[0]['lr']=.0004
        ix=torch.as_tensor(rng.integers(len(targets),size=16),device='cuda')
        hist,b,f,m,prior=[a[ix] for a in data]
        v=net(obs[ix//10],hist,b,f,m,(ix%10)/9,*e.spec[2:],prior)
        loss=((f+prior+v-targets[ix])/.02).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
    pd.DataFrame(trace).to_csv(path,index=False)
    write_json(OUT/f'cost-{k}-{seed}.json',dict(parameters=sum(p.numel() for p in net.parameters()),updates=800,
        minibatch_windows=12800,common_physical_window_exposures=len(h)*10,own_rollout_window_exposures=len(obs)*10,
        validation_window_exposures=len(val[0])*90,validation_checks=9,arm_native_batch_calls=e.native.calls-calls,
        common_native_batch_calls=410,common_seconds=sec,own_refresh_seconds=sec2,arm_seconds=time.perf_counter()-tic))
    print(seed,k,best,flush=True)

def main():
    configure()
    f=get('fit');v=get('selection');raw=f[0].cuda(),f[2].cuda();val=v[0].cuda(),v[2].cuda()
    for seed in SEEDS:
        e=Engine(seed);shared,sec=acquire(e,raw[0],'archived_direct')
        for kind in ('strong_free','strong_split'):run(e,seed,kind,raw,val,shared,sec)
        del shared
    lock=json.loads((OUT/'final-lock.json').read_text());s=lock['scores'];v=lock['fluct']
    for k in ('strong_free','strong_split'):
        g=[pd.read_csv(OUT/f'{k}-{seed}.csv') for seed in SEEDS]
        s[k]=np.mean([t.mse.min() for t in g]);v[k]=np.mean([t.loc[t.mse.idxmin(),'fluct'] for t in g])
    free=min(('free','free_fresh'),key=s.get);split=min(('split','split_fresh'),key=s.get)
    strong=min((free,'strong_free','archived_direct','corr_refit'),key=s.get)
    candidate=min((split,'strong_split'),key=s.get)
    baseline=min((strong,'mean318','detach318','mean'),key=s.get)
    passed=s[candidate]<.98*s[strong] and v[candidate]<v[strong] and s[candidate]<s[baseline]
    lock.update(weights={p.name:digest(p) for p in sorted(OUT.glob('*.pt'))},strong_protocol=digest(HERE/'strong-protocol.json'),
                strong_direct=strong,free=free,split=split,best_split=candidate,selected=candidate if passed else baseline,passed=bool(passed))
    write_json(OUT/'study-lock.json',lock)
if __name__=='__main__':main()
