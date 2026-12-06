"""Compare source-fitted observable utility on already scored same-boundary cadence pairs."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from readout import HERE,TRAIN,matrices,design,weights,sha
from features import CURRENT,TIME,persistence,turnover,shuffled_order

SCOPE=HERE.parent
CAD=SCOPE/'sampling_transfer'
PAIR='spatial_refit'
TARGET='relative_utility'
ARMS={'stride':['log_stride'],'activity':['log_stride']+CURRENT,
      'turnover':['log_stride']+CURRENT+TIME,
      'shuffled':['log_stride']+CURRENT+[f'shuffled_{x}' for x in TIME]}

def fit_observable():
    paths=[HERE/f'{r}_windows.csv.gz' for r in TRAIN]
    t=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    t=t[t.contrast.eq(PAIR)].copy()
    t['log_stride']=np.log(t.rate)
    target=(t.history-t.native_direction)/(t.history+t.native_direction).clip(lower=1e-14)
    w=weights(t)
    out={}
    for arm,cols in ARMS.items():
        z=matrices(t,cols);mu=w@z;sig=np.sqrt(np.maximum(w@((z-mu)**2),1e-8))
        x=design(z,mu,sig)
        reg=np.eye(x.shape[1])*.03
        reg[0,0]=1e-10
        b=np.linalg.solve((x.T*w)@x+reg,x.T@(w*target.to_numpy()))
        out[arm]=dict(columns=cols,mu=mu.tolist(),sig=sig.tolist(),coeff=b.tolist())
    lock=dict(arms=out,source={p.name:sha(p) for p in paths},code=sha(Path(__file__)))
    (HERE/'observable_lock.json').write_text(json.dumps(lock,indent=2)+'\n')

@torch.no_grad()
def cadence_features(role):
    from fit_state import device
    device()
    spec=importlib.util.spec_from_file_location('cadence_score',CAD/'score.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from state_data import digest
    src=mod.NTNU
    rows=pd.read_csv(CAD/f'{role}_leads.csv.gz')
    keys=['file','origin','boundary','rate']
    values=rows[rows.arm.isin(('spatial_signed_42_1200','spatial_history_42_1200'))].groupby(keys+['arm']).mse.mean().unstack()
    moment=rows[rows.lead.eq(1)].drop_duplicates(keys).set_index(keys)
    plan_file,key=('reservation.json','records') if role=='ntnu' else ('mesh_reservation.json','selected')
    records=json.loads((src/plan_file).read_text())[key]
    loader=mod.wave_reader(records) if role=='ntnu' else mod.mesh_reader
    data=[]
    trials=mod.tasks(role)
    for q in records:
        name=q['file'] if role=='ntnu' else f"cylinder_flow_test_{q['record']:03d}"
        wanted=np.unique(np.concatenate([j[:20] for _,_,j in trials]))
        present=loader(q,wanted)
        blob=[];meta=[]
        for edge,rate,samples in trials:
            key=(name,int(samples[0]),edge,rate)
            if key not in moment.index:continue
            assert all(present[int(k)][0] is not None for k in samples[:20])
            x=torch.from_numpy(np.stack([present[int(k)][0] for k in samples[:20]],1)).cuda()
            assert digest(x[None])==moment.loc[key,'x_sha'],key
            s=values.loc[key,'spatial_signed_42_1200']
            h=values.loc[key,'spatial_history_42_1200']
            meta.append(dict(file=name,boundary=edge,rate=rate,role=role,log_stride=np.log(rate),
                             group=moment.loc[key,'group'],mse_full=s,mse_history=h,relative_utility=(h-s)/(h+s)))
            blob.append(x)
        x=torch.stack(blob)
        _,p=persistence(x)
        f=torch.cat([p,turnover(x),turnover(shuffled_order(x))],1)
        data.append(pd.concat([pd.DataFrame(meta),pd.DataFrame(f.cpu().numpy(),columns=CURRENT+TIME+[f'shuffled_{t}' for t in TIME])],axis=1))
    return pd.concat(data,ignore_index=True)

def run():
    lock=json.loads((HERE/'observable_lock.json').read_text())
    assert lock['code']==sha(Path(__file__))
    for p,h in lock['source'].items():assert sha(HERE/p)==h
    panels=[]
    for role in ('ntnu','meshgraphnets'):
        data=cadence_features(role)
        for arm,m in lock['arms'].items():
            a=design(matrices(data,m['columns']),m['mu'],np.asarray(m['sig']))@np.asarray(m['coeff'])
            panels.append(data.assign(arm=arm,estimated_utility=a))
    d=pd.concat(panels,ignore_index=True)
    d.to_csv(HERE/'boundary_observables.csv.gz',index=False)
    groups=['file','boundary','role','arm']
    fixed=[]
    for c in (2,3):
        p=d[d.rate.eq(1)].merge(d[d.rate.eq(c)],on=groups,validate='one_to_one',suffixes=('_1','_b'))
        actual=p[TARGET+'_b']-p[TARGET+'_1']
        pred=p.estimated_utility_b-p.estimated_utility_1
        p['ordering']=np.select([pred*actual>0,pred==0],[1.,.5],default=0.)
        p['switch']=(p[TARGET+'_b']>0)!=(p[TARGET+'_1']>0)
        p['delta_actual']=actual;p['delta_score']=pred
        p['rate']=c
        fixed.append(p[[*groups,'group_1','rate','ordering','switch','delta_actual','delta_score']])
    tab=pd.concat(fixed,ignore_index=True)
    tab.to_csv(HERE/'boundary_pairs.csv',index=False)
    g=tab.groupby(['role','arm','rate','file'])[['ordering','switch','delta_actual','delta_score']].mean()
    g.groupby(level=[0,1,2]).mean().to_csv(HERE/'boundary_summary.csv')
    print(len(d)//len(ARMS),len(tab)//len(ARMS),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    a=p.parse_args()
    if a.prepare:fit_observable()
    else:run()

