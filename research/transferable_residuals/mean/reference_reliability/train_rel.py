import argparse
import csv
import hashlib
import json
import math
import time
import numpy as np
import pandas as pd
from risk_net import HERE,PrefixRisk,torch,cv_stats,pool
from prefix_reliability import batch
from fit_state import device,probability

def retime(field,coords):
    coords=coords.clamp(0,field.shape[2]-1)
    a=coords.long();b=(a+1).clamp_max(field.shape[2]-1)
    index=lambda k:k[:,None,:,None,None].expand(-1,field.shape[1],-1,*field.shape[-2:])
    return torch.lerp(field.gather(2,index(a)),field.gather(2,index(b)),(coords-a)[:,None,:,None,None])
def views(x,q,y,gen,kind):
    if kind=='nominal':return x,q,y
    n=len(x); rand=lambda shape:torch.rand(shape,device=x.device,generator=gen)
    if kind=='slow': rate=x.new_full((n,1),.13);noisy=False
    elif kind=='noise': rate=x.new_full((n,1),.035);noisy=True
    else: rate=10**(-2*rand((n,1)));noisy=True
    time=torch.arange(20,device=x.device,dtype=x.dtype)[None]
    h=retime(x,19-(19-time)*rate)
    # Interpolate across the genuine boundary frame. Future frames enter target only.
    target=retime(torch.cat([x[:,:,-1:],y],2),(1+time)*rate)
    if noisy:
        donor=x.roll(1,0);ix=rand((n,20)).argsort(1)
        obs=retime(donor-donor.mean(2,keepdim=True),ix.to(x.dtype))
        amount=(.12+rand((n,1,1,1,1))*.45) if kind!='noise' else .25
        h=h+amount*obs
    if kind=='train':
        # A time-consistent issued path or the same original path interpreted
        # on the wrong clock. Neither reference uses a target.
        alt=retime(torch.cat([x[:,:,-1:],q],2),(1+time)*rate)
        q=torch.where(rand((n,1,1,1,1))<.5,q,alt)
    return h,q,target

def weights(x,y):
    var=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4))
    return (var+.000004).reciprocal()

@torch.inference_mode()
def val(net,data):
    x,q,y,meta=data;records=[]
    for kind in ['nominal','slow','noise']:
        result=[]
        for j in range(0,len(x),5):
            h,r,t=views(x[j:j+5],q[j:j+5],y[j:j+5],torch.Generator(device='cuda').manual_seed(11829+j),kind)
            got=net(h,r);flat=lambda d:(d-t).square().flatten(1).mean(1)
            result.extend(torch.stack([flat(got),flat(r),flat(h.mean(2,keepdim=True)),flat(h[:,:,-1:])],1).cpu().tolist())
        by=pd.DataFrame(result,columns=['p','q','mean','last']).join(pd.DataFrame(meta)).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
        norm=by.q if kind=='nominal' else by[['q','mean','last']].min(1)
        records.append(float((by.p/norm).mean()))
    return records

def run(arm,seed,steps,tr,va):
    x,q,y,meta=tr;torch.manual_seed(seed)
    if arm.startswith('trend') or arm=='hist_clean':
        from trend_net import TrendMix
        m=TrendMix(arm).cuda()
    else:
        m=PrefixRisk(arm).cuda()
    if arm=='population':
        prob=torch.tensor(probability(meta),device=x.device,dtype=x.dtype)
        avg=x.new_zeros(2,2,4);scale=x.new_zeros(2)
        for j in range(0,len(x),8):
            sl=slice(j,j+8)
            feat=torch.stack(cv_stats(x[sl]),1).mean((-1,-2))
            avg+=(prob[sl,None,None,None]*feat).sum(0)
            scale+=(prob[sl,None]*(x[sl]-x[sl].mean(2,keepdim=True)).square().mean((2,3,4))).sum(0)
        m.prior.copy_(avg/scale[None,:,None].clamp_min(1e-12))
    order=np.random.default_rng(seed).choice(len(x),(steps,8),p=probability(meta))
    gen=torch.Generator(device='cuda').manual_seed(12292+seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.002);start=time.perf_counter();best=math.inf;best_nominal=math.inf
    logs=[]
    for k in range(steps+1):
        line=dict(step=k)
        if k%150==0 or k==steps:
            ns,ss,js=val(m,va);score=.5*math.log(ns)+.25*math.log(ss)+.25*math.log(js)
            line.update(nominal=ns,slow=ss,noise=js,score=score)
            if ns<best_nominal:
                best_nominal=ns
                torch.save(dict(weights=m.state_dict(),arm=arm,seed=seed,step=k,scores=[ns,ss,js]),HERE/f'{arm}_{seed}_nominal.pt')
            if score<best:
                best=score
                torch.save(dict(weights=m.state_dict(),arm=arm,seed=seed,step=k,scores=[ns,ss,js]),HERE/f'{arm}_{seed}.pt')
            print(arm,seed,k,ns,ss,js,flush=True)
        if k<steps:
            ix=order[k]
            mode='nominal' if k%2==0 or arm in ('plain','trend_plain') else 'train'
            h,r,t=views(x[ix],q[ix],y[ix],gen,mode)
            pred=m(h,r);w=weights(h,t);loss=((pred-t).square().flatten(1).mean(1)*w).mean()
            opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),2)
            opt.step()
            if k==int(.7*steps):opt.param_groups[0]['lr']=.0005
            line.update(loss=float(loss.detach()),gradient=float(grad),mode=mode)
        logs.append(line)
        if k%150==0 or k==steps:pd.DataFrame(logs).to_csv(HERE/f'{arm}_{seed}_curve.csv',index=False)
    with (HERE/'runs.jsonl').open('a') as f:f.write(json.dumps(dict(arm=arm,seed=seed,updates=steps,seconds=time.perf_counter()-start,selection=best))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['risk','free','plain','global']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--steps',type=int,default=1800)
    args=p.parse_args();device();tr=batch('fit');va=batch('source_selection')
    for arm in args.arms:
        for seed in args.seeds:run(arm,seed,args.steps,tr,va)
