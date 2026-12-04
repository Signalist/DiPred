import time
import numpy as np
import pandas as pd
import torch
from .core import *

@torch.no_grad()
def states(e,h,kind,net=None):
    fields=[[] for _ in range(4)]
    tic=time.perf_counter()
    for x in h.split(8):
        local=list(e.issue(x,10,kind,net))
        for bank,seq in zip(fields,zip(*local)):
            bank.append(torch.stack(seq,1).flatten(0,1))
    torch.cuda.synchronize()
    return [torch.cat(a) for a in fields],time.perf_counter()-tic

@torch.no_grad()
def validation(e,h,y,kind,net):
    outputs=[]
    for a in h.split(8): outputs.append(torch.stack([r[-1] for r in e.issue(a,10,kind,net)],1))
    err=torch.cat(outputs)-y
    return err.square().mean().item(),(err-err.mean(3,keepdim=True)).square().mean().item()

def train_one(e,seed,kind,raw,val,shared,sec):
    path=OUT/f'{kind}-{seed}.csv'
    if path.is_file() and (OUT/f'cost-{kind}-{seed}.json').is_file() and (OUT/f'{kind}-{seed}.pt').is_file() and (OUT/f'{kind}-{seed}-last.pt').is_file():
        return
    h,y=raw; hv,yv=val
    torch.manual_seed(seed)
    net=Readout(kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(812+seed)
    best=float('inf'); trace=[];tic=time.perf_counter();calls=e.native.calls
    inp=shared;obs=h;targets=y.flatten(0,1)
    for j in range(801):
        if j%100==0:
            a,v=validation(e,hv,yv,kind,net)
            trace.append(dict(step=j,mse=a,fluct=v,elapsed=time.perf_counter()-tic))
            if a<best:
                best=a
                torch.save(dict(step=j,model=net.state_dict()),OUT/f'{kind}-{seed}.pt')
        if j==800:break
        if j==400:
            ids=np.concatenate([8*i+rng.choice(8,2,replace=False) for i in range(len(h)//8)])
            obs=h[ids];targets=y[ids].flatten(0,1)
            inp,own_seconds=states(e,obs,kind,net)
            for group in opt.param_groups:group['lr']=.0004
        ix=torch.as_tensor(rng.integers(len(targets),size=16),device='cuda')
        hist,b,f,m=[v[ix] for v in inp]
        d=net(obs[ix//10],hist,b,f,m,(ix%10)/9,*e.spec[2:])
        loss=((f+m+d-targets[ix])/.02).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
    torch.save(dict(step=800,model=net.state_dict()),OUT/f'{kind}-{seed}-last.pt')
    pd.DataFrame(trace).to_csv(path,index=False)
    write_json(OUT/f'cost-{kind}-{seed}.json',dict(parameters=sum(p.numel() for p in net.parameters()),updates=800,
        minibatch_windows=12800,common_physical_window_exposures=len(h)*10,own_rollout_window_exposures=len(obs)*10,
        validation_window_exposures=len(hv)*90,validation_checks=9,arm_native_batch_calls=e.native.calls-calls,
        common_native_batch_calls=10*((len(h)+7)//8),common_seconds=sec,own_refresh_seconds=own_seconds,arm_seconds=time.perf_counter()-tic))
    print(kind,seed,'best',best,'start',trace[0]['mse'],flush=True)

def main():
    configure()
    fit=get('fit');val=get('selection')
    raw=fit[0].cuda(),fit[2].cuda()
    selection=val[0].cuda(),val[2].cuda()
    for seed in SEEDS:
        e=Engine(seed)
        shared,sec=states(e,raw[0],'mean318')
        for kind in CFG['architectures']:train_one(e,seed,kind,raw,selection,shared,sec)
        del shared
        if seed==42:
            tracks={k:pd.read_csv(OUT/f'{k}-42.csv') for k in CFG['architectures']}
            opt={k:g.loc[g.mse.idxmin()] for k,g in tracks.items()}
            passed=bool(opt['split'].mse<.99*opt['free'].mse and opt['split'].mse<.98*tracks['split'].mse.iloc[0] and opt['split'].fluct<tracks['split'].fluct.iloc[0])
            write_json(OUT/'pilot.json',dict(joint_gate=passed,selected={k:int(v.step) for k,v in opt.items()}))
    scores={}
    for k in CFG['architectures']:
        scores[k]=float(np.mean([pd.read_csv(OUT/f'{k}-{s}.csv').mse.min() for s in SEEDS]))
    candidate='mean' if scores['mean']<scores['free'] else 'free'
    def fluct(k,s):
        v=pd.read_csv(OUT/f'{k}-{s}.csv');return v.loc[v.mse.idxmin(),'fluct']
    if scores['split']<.98*scores['free'] and np.mean([fluct('split',s)-fluct('free',s) for s in SEEDS])<0:
        candidate='split'
    for k,file in [('mean318','trajectory_direct'),('detach318','trajectory_direct_detach'),('archived_direct','direct_common_closed')]:
        scores[k]=float(np.mean([np.load(LONG/'leads'/f'selection-20-{file}-{s}.npz')['mse'].mean(dtype='d') for s in SEEDS]))
    overall=min([candidate,'mean318','detach318','archived_direct'],key=scores.get)
    write_json(OUT/'lock.json',dict(weights={p.name:digest(p) for p in sorted(OUT.glob('*.pt'))},
       protocol=digest(HERE/'protocol.json'),scores=scores,candidate=candidate,overall=overall))
if __name__=='__main__':main()
