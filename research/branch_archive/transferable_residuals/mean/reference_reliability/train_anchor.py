"""Registered source-only training with localized reference corruption."""
import argparse
import json
import math
import time
import numpy as np
import pandas as pd
from anchored_risk import AnchoredRisk
from risk_net import HERE,torch,F
from train_rel import batch,views,weights,val
from fit_state import device,probability

def local_ref(h,r,rng):
    n=len(h);m=h.mean(2,keepdim=True)
    donor=(r-m).roll(1,0).roll(8,-1)
    mask=torch.rand((n,1,4,8),device=r.device,generator=rng)
    mask=F.interpolate(mask,size=h.shape[-2:],mode='nearest')[:,:,None]
    return torch.where(mask>.5,m+donor,r)
@torch.inference_mode()
def local_val(net,va):
    x,q,y,meta=va;values=[]
    for j in range(0,len(x),5):
        sl=slice(j,j+5);h,r,t=x[sl],q[sl],y[sl]
        r=local_ref(h,r,torch.Generator(device='cuda').manual_seed(5099+j))
        pred=net(h,r);m=h.mean(2,keepdim=True);l=h[:,:,-1:]
        values.extend(torch.stack([(v-t).square().flatten(1).mean(1) for v in (pred,r,m,l)],1).cpu().tolist())
    by=pd.DataFrame(values,columns=['p','q','mean','last']).join(pd.DataFrame(meta)).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
    return float((by.p/by[['q','mean','last']].min(1)).mean())
def run(arm,seed,tr,va):
    torch.manual_seed(seed);net=AnchoredRisk(arm).cuda();x,q,y,meta=tr;steps=1800
    ids=np.random.default_rng(seed).choice(len(x),(steps,8),p=probability(meta));rng=torch.Generator(device='cuda').manual_seed(4619+seed)
    opt=torch.optim.AdamW(net.gate.parameters(),lr=.002);best=math.inf;log=[];clock=time.perf_counter()
    for k in range(steps+1):
        row=dict(step=k)
        if k%150==0:
            n,s,j=val(net,va);local=local_val(net,va)
            score=.4*math.log(n)+.2*(math.log(s)+math.log(j)+math.log(local))
            row.update(nominal=n,slow=s,noise=j,local=local,score=score)
            if score<best:
                best=score;torch.save(dict(arm=arm,seed=seed,step=k,scores=[n,s,j,local],weights=net.state_dict()),HERE/f'{arm}_{seed}.pt')
            print(arm,seed,k,n,s,j,local,flush=True)
        if k<steps:
            ix=ids[k];mode='train' if k%4 in (1,3) else 'nominal'
            h,r,t=views(x[ix],q[ix],y[ix],rng,mode)
            if k%4 in (2,3):r=local_ref(h,r,rng)
            out=net(h,r);loss=((out-t).square().flatten(1).mean(1)*weights(h,t)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.gate.parameters(),2)
            opt.step();row.update(loss=float(loss),gradient=float(grad),mode=mode)
            if k==1260:opt.param_groups[0]['lr']=.0005
        log.append(row)
        if k%150==0:pd.DataFrame(log).to_csv(HERE/f'{arm}_{seed}_curve.csv',index=False)
    with (HERE/'runs.jsonl').open('a') as f:f.write(json.dumps(dict(arm=arm,seed=seed,updates=steps,seconds=time.perf_counter()-clock,selection=best))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['anchor_local','anchor_patch']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);args=p.parse_args()
    device();tr=batch('fit');va=batch('source_selection')
    assert pd.read_csv(HERE/'hist_clean_42_curve.csv').step.max()==1800
    for a in args.arms:
        for s in args.seeds:run(a,s,tr,va)
