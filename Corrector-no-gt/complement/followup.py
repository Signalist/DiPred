"""Prospective test of source-selected paid-call decisions and withheld-prefix reliability checks."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from long_piv.io_data import id_key
from .data import CACHE,OUT,ROOT,SEEDS,save,digest,read,records,prepare,write_record
from .seal import verify as primary
from .rollout import transition
from .references import Reference,Native
from .stopping import PLANS,covariates,choose
from . import hindcast
def identity():
    cfg=json.loads((OUT/'ledger.json').read_text())
    hist=cfg['history']['fsi'];used={id_key(k)[0] for k in hist['prior_long']+hist['prior_conditional']}
    ids=sorted([k for k in hist['unused_before_round'] if id_key(k)[0] not in used],key=id_key)
    physical=[dict(domain='fsi',kind='real',file=f,re=id_key(f)[0]) for f in ids]
    controlled=[dict(r,kind='numerical') for r in records('forced_test')]
    roles={'fresh_driven_sim':controlled,'fresh_deforming':physical,'known_driven_middle':records('forced_test'),'known_driven_ends':records('forced_test')}
    datasets={}
    for name,group in roles.items():
        meta=prepare(group[0]['domain'],group[0]['kind'])
        datasets[name]=[]
        for r in group:
            m=meta[r['file']]
            starts=[1380] if name=='known_driven_middle' else [0,m['shape'][0]-1220]
            if min(starts)<0 or max(starts)+1220>m['shape'][0]:raise ValueError(r)
            datasets[name].append(dict(**r,starts=starts,frames=m['shape'][0],dt=m['dt']))
    return datasets
def assets():
    paths=[ROOT/(k+'.py') for k in ('stopping','hindcast','followup')]
    paths+=[OUT/f'stopping_{d}_{s}.json' for d in ('station','forced') for s in SEEDS]
    paths+=[OUT/f'hindcast_model_{s}.json' for s in SEEDS]+[OUT/'freeze.json',ROOT/'FOLLOWUP_PROTOCOL.md']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}
def seal():
    primary()
    p=OUT/'followup_freeze.json'
    if p.exists():raise RuntimeError('existing followup freeze')
    save(p,dict(primary_freeze='950897bc516354a63bb35af20aa5a9f998f6b21b',assets=assets(),roles=identity(),plans=PLANS,
                stopping_domain='forced',hindcast_domain='station',main='average of 1–200 and 161–200 squared error',
                comparisons=['source-best fixed closed and open','always short or long','fixed schedules randomized to match average calls',
                             'hindsight best equal-cost convex hull of five fixed closed schedules', 'native','reference'],
                inference='Mean starts and seeds per file, then files per Re. Record all independent Re. Paired Re bootstrap descriptive in small cohorts. Stress-test by frame index, with no interpretation of FSI dt=1 as seconds.'))
    (OUT/'followup_freeze.sha256').write_text(digest(p)+'\n')
def verify():
    primary();p=OUT/'followup_freeze.json';cfg=json.loads(p.read_text())
    if cfg['assets']!=assets() or digest(p)!=(OUT/'followup_freeze.sha256').read_text().strip():raise RuntimeError('supplemental freeze mismatch')
    return cfg
def rows(tag):
    group=verify()['roles'][tag]
    return [dict(r,start=s) for r in group for s in r['starts']]
def materialize(tag):
    group=verify()['roles'][tag]
    meta=prepare(group[0]['domain'],group[0]['kind'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(write_record,[(r,meta[r['file']]) for r in group]))
    save(OUT/f'data_followup_{tag}.json',data)
def model(seed):
    return json.loads((OUT/f'stopping_forced_{seed}.json').read_text())
class ConditionalHandoff:
    def __init__(self,seed):
        self.cfg=model(seed);self.net=Native('forced',seed);self.reference=Reference('forced')
    @torch.inference_mode()
    def __call__(self,x,H):
        if H%20 or H<20 or H>1200:raise ValueError(H)
        ref=self.reference.build(x,H);scale=self.net.scale(x);h=x;seq=[];count=torch.zeros(len(x),device=x.device)
        first=self.net(x,scale);z=covariates(x,first,ref);m=self.cfg['model']
        flag=m['sign']*(z[:,m['j']]-m['cut'])>0
        p=torch.where(flag,self.cfg['long'][0],self.cfg['short'][0]);mix=torch.where(flag,self.cfg['long'][1],self.cfg['short'][1])
        for j in range(H//20):
            r=ref['R'][:,:,20*j:20*j+20];g=((j-p+1)/(mix+1)).clamp(0,1);live=g<1
            v=r.clone()
            if live.any():
                b=first[live] if j==0 else self.net(h[live],scale[live])
                v[live]=b+g[live,None,None,None,None]*(r[live]-b)
                count+=live
            h=v;seq.append(v)
        return torch.cat(seq,2),count,flag

@torch.inference_mode()
def stopping(tag,seed):
    group=rows(tag);plans=PLANS['forced'];cfg=model(seed);net=Native('forced',seed);reference=Reference('forced');entries=[];checks=[]
    for i in range(0,len(group),6):
        part=group[i:i+6];x=read(part,0,20);y=read(part,20,1200);ref=reference.build(x,1200);sc=net.scale(x)
        states=[x]*len(plans);ind=x;examples=[]
        for j in range(60):
            r=ref['R'][:,:,j*20:j*20+20];target=y[:,:,j*20:j*20+20]
            ind=net(ind,sc)
            if j==0:
                feat=covariates(x,ind,ref).cpu().numpy()
                take=choose(feat,cfg['model'])
                action=torch.tensor(take,dtype=torch.bool,device=x.device)
            live=[k for k,plan in enumerate(plans) if transition(j,plan)<1]
            if j==0:bb={k:ind for k in live}
            elif live:bb=dict(zip(live,net(torch.cat([states[k] for k in live]),sc.repeat(len(live),1,1,1,1)).split(len(x))))
            outputs={'native':ind,'reference':r}
            for k,plan in enumerate(plans):
                g=transition(j,plan);v=r if g==1 else bb[k]+g*(r-bb[k])
                o=r if g==1 else ind+g*(r-ind)
                outputs[f'closed{k}']=v;outputs[f'open{k}']=o;states[k]=v
            chosen=torch.where(action[:,None,None,None,None],states[-1],states[0])
            outputs['conditional']=chosen
            if not i:examples.append(chosen)
            for k,v in outputs.items():
                err=(v-target).square().mean((1,2,3,4)).cpu().numpy()
                for row,e,select,signal in zip(part,err,take,feat[:,cfg['model']['j']]):
                    entries.append((row['file'],row['re'],row['start'],j,k,e,bool(select),float(signal)))
        if not i:
            actual,calls,flag=ConditionalHandoff(seed)(x,1200)
            expected=torch.cat(examples,dim=2)
            ratio=float((actual-expected).abs().max()/x.square().mean().sqrt().clamp_min(1.e-10))
            if not np.array_equal(take,flag.cpu().numpy()) or ratio>.002:raise RuntimeError(('deploy mismatch',tag,ratio))
            np.testing.assert_array_equal(calls.cpu().numpy(),np.where(take,sum(plans[-1]),sum(plans[0])))
            checks.append(dict(max_error_over_prefix_rms=ratio,calls=calls.tolist()))
    df=pd.DataFrame(entries,columns=['file','re','start','j','arm','mse','long','signal'])
    df.to_csv(OUT/f'stopping_eval_{tag}_{seed}.csv.gz',index=False)
    save(OUT/f'stopping_check_{tag}_{seed}.json',checks)
    print(tag,seed,'stopping',len(group),flush=True)
def diagnostics(tag,seed):
    group=rows(tag);d=hindcast.measure(group,read,seed)
    d.update(domain=np.array([tag]*len(group)))
    conf=json.loads((OUT/f'hindcast_model_{seed}.json').read_text())['models']
    frames=[]
    for method in hindcast.SETTINGS:
        chosen=hindcast.choose(d,conf[method],method)
        frames.append(hindcast.score(d,chosen).assign(method=method,seed=seed))
    pd.concat(frames).to_csv(OUT/f'hindcast_eval_{tag}_{seed}.csv.gz',index=False)
    print(tag,seed,'validation',len(group),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['seal','verify','data','score']);p.add_argument('tag',nargs='?');a=p.parse_args();configure()
    if a.action=='seal':seal()
    elif a.action=='verify':verify()
    elif a.action=='data':materialize(a.tag)
    else:
        verify()
        for s in SEEDS:
            if not (OUT/f'stopping_eval_{a.tag}_{s}.csv.gz').is_file():stopping(a.tag,s)
            if not (OUT/f'hindcast_eval_{a.tag}_{s}.csv.gz').is_file():diagnostics(a.tag,s)
