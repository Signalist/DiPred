"""Frozen source and already-used development panels. Never traverses new settings."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from history import ROOT,EXPERTS,restore_history,features,risk_logits
from modal import restore_modal,modal_features,NAMES
from kriging import restore_kernel,context
from fit_state import device,load_split
from state_data import file_hash
from ref_model import load_reference
from evaluate import metrics
from common import load
from checks import two_forecast
STUDY=ROOT.parents[1]
sys.path.insert(0,str(STUDY))
from external_data import CACHE
from prefix_reliability import Reliability


def build():
    nets={}
    for name in ('backtest','direct','no_backtest','no_ols'):
        for seed in (42,7,109):
            for tag in ('','_long'):
                f=ROOT/f'{name}_{seed}{tag}.pt'
                if f.exists():nets[name+tag,seed]=(restore_history(name,seed,tag=tag),'lag',f)
    for name in ('backtest','no_backtest'):
        f=ROOT/f'{name}_42_modal.pt'
        if f.exists():nets[name+'_modal',42]=(restore_modal(name,42),'modal',f)
    for name in ('calibrated','ignore_backtest','shared'):
        for seed in (42,7,109):
            f=ROOT/f'kernel_{name}_{seed}.pt'
            if f.exists():nets['kernel_'+name,seed]=(restore_kernel(name,seed),'kernel',f)
    nets['kernel_analytic',0]=(restore_kernel('analytic'),'kernel',None)
    old=Reliability('history').cuda().eval()
    old.load_state_dict(torch.load(STUDY/'prefix_history_42.pt',map_location='cuda')['weights'])
    nets['old_local_history',42]=(old,'old',STUDY/'prefix_history_42.pt')
    nets['old_direct_history',42]=(load_reference('history_y',42),'old',ROOT.parent/'ref_history_y_42.pt')
    return nets

def freeze(nets):
    weights={str(p.relative_to(STUDY)):file_hash(p) for net,fam,p in nets.values() if p}
    weights[str((ROOT/'global_lag.pt').relative_to(STUDY))]=file_hash(ROOT/'global_lag.pt')
    info=dict(collection='Used historical and development files only, model selection only original source validation.',
        unsealed_settings_used=False,source_fit_files=31,source_selection_files=15,models=sorted(f'{k[0]}@{k[1]}' for k in nets),
        weights=weights,code={name:file_hash(ROOT/name) for name in ['history.py','modal.py','kriging.py','train.py','train_modal.py','train_kernel.py','score.py','checks.py']},
        development_manifests={name:file_hash(STUDY/(name+'_cache.json')) for name in ('confirm','reserve','foil')},source_manifest=file_hash(STUDY.parent/'residual_state_20x20/results/cache.json'))
    p=ROOT/'source_freeze.json'
    if p.exists():assert json.loads(p.read_text())==info,'lock changed'
    else:p.write_text(json.dumps(info,indent=2)+'\n')


def source_data():
    for domain in ('source_selection','development','historical'):
        d=load_split(domain);b=load(domain)
        assert d['rows']==b['rows']
        for i in range(0,len(d['rows']),6):
            sl=slice(i,i+6);rows=[dict(phase=domain,domain=domain,group=r['re'],file=r['file'],origin=r['origin']) for r in d['rows'][sl]]
            bases={k:d[v][sl].cuda() for k,v in [('native','b'),('simple','simple'),('linear','linear')]}
            bases['strong_direct']=b['base'][sl].cuda()
            yield rows,d['x'][sl].cuda(),d['y'][sl].cuda(),bases


def external_data():
    lock=json.loads((ROOT/'source_freeze.json').read_text())
    for phase in ('confirm','reserve','foil'):
        path=STUDY/(phase+'_cache.json');assert file_hash(path)==lock['development_manifests'][phase]
        for r in json.loads(path.read_text())['records']:
            f=CACHE/phase/r['cache'];assert file_hash(f)==r['sha256']
            b=torch.load(f,map_location='cuda')
            rows=[dict(phase=phase,domain=r['domain'],group=r['group'],file=r['file'],origin=o) for o in r['origins']]
            yield rows,b['x'],b['y'],{k:b[v] for k,v in [('native','b'),('simple','simple'),('linear','linear'),('strong_direct','v'),('fno_native','fno')]}

def store(rows,name,seed,f,y,base,out,leads):
    met,curve=metrics(f,y,base)
    d=f-base
    met['signed_dot']=(d*(y-base)).mean((1,2,3,4));met['net_vs_mean']=(y-base).square().mean((1,2,3,4))-met['mse']
    if not all(a.isfinite().all() for a in met.values()):raise ValueError(name+' nonfinite metric')
    a=torch.stack(list(met.values()),1).cpu().numpy()
    cur=curve.cpu().numpy()
    for i,r in enumerate(rows):
        md=dict(**r,arm=name,seed=seed)
        out.append(dict(**md,**dict(zip(met,a[i]))))
        leads.extend(dict(**md,lead=j+1,mse=e) for j,e in enumerate(cur[i]))

@torch.inference_mode()
def score(split,nets):
    outcomes=[];lead=[];checks=[];w=torch.load(ROOT/'global_lag.pt',map_location='cuda')
    seen=set()
    for rows,x,y,baselines in (source_data() if split=='source' else external_data()):
        for r in rows:
            key=(r['domain'],r['file'],r['origin']);assert key not in seen;seen.add(key)
        fields=features(x);modal=modal_features(x);cov=context(x)
        h,s,m,ar,risk=fields
        baselines.update(global_lag=m+torch.einsum('bcshw,cst->bcthw',x-m,w))
        for i,nm in enumerate(EXPERTS):baselines[nm]=m+s[:,:,None]*ar[:,:,i]
        baselines['prequential']=m+s[:,:,None]*(risk_logits(risk).softmax(2)*ar).sum(2)
        for i,nm in enumerate(NAMES[3:],3):baselines[nm]=m+s[:,:,None]*modal[3][:,:,i]
        baselines['prequential_modal']=m+s[:,:,None]*(risk_logits(modal[-1]).softmax(2)*modal[3]).sum(2)
        base=baselines['mean']
        baseline2,past,gain=two_forecast(x);baselines['prefix_two_ols']=baseline2
        present=((y-base).square()-(y-baselines['last']).square()).mean((1,2,3,4))
        checks.extend(dict(**r,past_advantage=float(pp),future_advantage=float(yy),weight_last=float(gg)) for r,pp,yy,gg in zip(rows,past,present,gain))
        for name,f in baselines.items():store(rows,name,0,f,y,base,outcomes,lead)
        for (name,seed),(net,fam,path) in nets.items():
            if fam=='old':f=net(x,x)
            elif fam=='lag':f=net.from_features(fields)
            elif fam=='modal':f=net.from_features(modal)
            elif fam=='kernel':f=net.from_cache(x,cov)
            store(rows,name,seed,f,y,base,outcomes,lead)
    pd.DataFrame(checks).to_csv(ROOT/f'{split}_past_future.csv',index=False)
    o=pd.DataFrame(outcomes);l=pd.DataFrame(lead)
    o.to_csv(ROOT/f'{split}_windows.csv.gz',index=False);l.to_csv(ROOT/f'{split}_leads.csv.gz',index=False)
    ids=['domain','file','arm','seed']
    cols=[k for k in outcomes[0] if k not in ['phase','domain','group','file','origin','arm','seed']]
    fs=o.groupby(ids)[cols].mean().reset_index();fs.to_csv(ROOT/f'{split}_files.csv.gz',index=False)
    averaged=fs.groupby(['domain','file','arm'])[cols].mean().reset_index()
    summ=averaged.groupby(['domain','arm'])[cols].mean().reset_index();summ.to_csv(ROOT/f'{split}_summary.csv',index=False)
    pair=[]
    registry=['backtest','no_backtest','direct','backtest_long','no_backtest_long','direct_long','backtest_modal','no_backtest_modal','kernel_calibrated','kernel_ignore_backtest','kernel_analytic','kernel_shared','prequential','global_lag','prefix_two_ols']
    for domain,data in averaged.groupby('domain'):
        for metric in ['mse','first','late','within','lag4']:
            t=data.pivot(index='file',columns='arm',values=metric)
            for a in registry:
                if a not in t:continue
                for comp in ['mean','last','global_lag','direct','no_backtest','no_ols','level_ar','old_local_history','old_direct_history','strong_direct','prefix_two_ols','kernel_analytic','kernel_ignore_backtest']:
                    if a==comp or comp not in t:continue
                    b=t[comp].values;q=t[a].values
                    ix=np.random.default_rng(82314).integers(len(b),size=(4000,len(b)))
                    lo,hi=np.quantile(100*(1-q[ix].mean(1)/b[ix].mean(1)),[.025,.975])
                    pair.append(dict(domain=domain,metric=metric,arm=a,baseline=comp,files=len(b),wins=int((q<b).sum()),mse_arm=float(q.mean()),mse_comp=float(b.mean()),gain=100*(1-q.mean()/b.mean()),lo=lo,hi=hi))
    pd.DataFrame(pair).to_csv(ROOT/f'{split}_pairs.csv',index=False)
    print((summ.pivot(index='arm',columns='domain',values='mse')*1e6).round(2).to_string(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','source','used']);a=p.parse_args();device();n=build()
    if a.phase=='freeze':freeze(n)
    else:
        freeze(n)
        score(a.phase,n)
