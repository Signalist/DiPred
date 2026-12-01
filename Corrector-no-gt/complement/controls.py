"""Fit a parameter-matched order-invariant residual and the forced-domain handoff schedules."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from .references import Reference,Native
from .data import OUT,WEIGHTS,SEEDS,CACHE,cases,read,save
from .policy import candidate_fields,orderless_descriptors,second_moments
from .residual import estimate
from .smooth import GRID
from .rollout import transition

@torch.inference_mode()
def orderless(domain):
    ref=Reference(domain)
    for seed in SEEDS:
        native=Native(domain,seed);parts={}
        for role in ('fit','dev'):
            rows=cases(domain+'_'+role,'train' if role=='fit' else 'eval')
            feats=[];grams=[];dots=[]
            orig=np.load(CACHE/f'residual_{domain}_{role}_{seed}.npz')
            for i in range(0,len(rows),8):
                part=rows[i:i+8];x=read(part,0,20);y=read(part,20,1200);b=native(x,native.scale(x))
                ctx=ref.build(x,1200,[r['file'] for r in part] if role=='fit' else None)
                f,off,sl=orderless_descriptors(x,ctx,b);feats.append(f.cpu().numpy());gs=[];ds=[]
                for t in range(0,1200,20):
                    fields=candidate_fields(ctx,t,off,sl,'ordered')
                    g,d=second_moments(fields,y[:,:,t:t+20]-ctx['R'][:,:,t:t+20],ctx['unit'])
                    gs.append(g);ds.append(d)
                grams.append(torch.stack(gs,1).cpu().numpy());dots.append(torch.stack(ds,1).cpu().numpy())
            merged=dict(orig)
            merged.update(ordered=np.concatenate(feats),gram=np.concatenate(grams),target=np.concatenate(dots))
            # The first three columns match the original decomposition exactly up to FP32 accumulation.
            np.testing.assert_allclose(merged['gram'][:,:,:3,:3],orig['gram'][:,:,:3,:3],atol=1e-6,rtol=2e-4)
            parts[role]=merged
        models,report=estimate(parts['fit'],parts['dev'])
        path=WEIGHTS/f'residual_{domain}_{seed}.json';current=json.loads(path.read_text());current['orderless']=models['ordered'];save(path,current)
        save(OUT/f'orderless_dev_{domain}_{seed}.json',[r for r in report if r['mode']=='ordered'])
        print('orderless',domain,seed,flush=True)

@torch.inference_mode()
def schedules(domain):
    ref=Reference(domain);rows=cases(domain+'_dev');table=[]
    for seed in SEEDS:
        native=Native(domain,seed)
        for i in range(0,len(rows),5):
            part=rows[i:i+5];x=read(part,0,20);y=read(part,20,200);r=ref.build(x,200)['R']
            sc=native.scale(x);h=torch.stack([x]*len(GRID));cost=[]
            for j in range(10):
                block=r[:,:,20*j:20*j+20]
                pred=block[None].repeat(len(GRID),1,1,1,1,1)
                live=[k for k,plan in enumerate(GRID) if transition(j,plan)<1]
                if live:
                    inputs=h[live].flatten(0,1);fsc=sc.repeat(len(live),1,1,1,1)
                    bb=torch.cat([native(v,s) for v,s in zip(inputs.split(40),fsc.split(40))]).reshape(len(live),*x.shape)
                    g=x.new_tensor([transition(j,GRID[k]) for k in live])[:,None,None,None,None,None]
                    pred[live]=bb+g*(block[None]-bb)
                e=(pred-y[None,:,:,j*20:j*20+20]).square().mean((2,3,4,5))
                cost.append(e);h=pred
            costs=torch.stack(cost,-1).cpu().numpy()
            for (p,m),profile in zip(GRID,costs):
                for row,out in zip(part,profile):table.append((seed,row['file'],row['re'],row['start'],p,m,out.mean(),out[-2:].mean()))
    df=pd.DataFrame(table,columns=['seed','file','re','start','prefix','mixed','early','tail'])
    df.to_csv(OUT/f'schedule_dev_{domain}.csv.gz',index=False)
    obj=df.groupby(['prefix','mixed','re'])[['early','tail']].mean().groupby(level=[0,1]).mean().mean(1)
    seq=sorted(GRID,key=lambda v:(obj[v],sum(v),v))
    save(WEIGHTS/f'{domain}_handoff.json',dict(hard=next(p for p in seq if p[1]==0),smooth=next(p for p in seq if p[1]>0),first_choice=seq[0]))
    print('schedule',domain,seq[:3],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('domain');a=p.parse_args();configure()
    (schedules if a.task=='schedules' else orderless)(a.domain)
