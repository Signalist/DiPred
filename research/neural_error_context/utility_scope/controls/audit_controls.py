"""Report file-paired uncertainty by domain, budget/identity and measured single-issue cost."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from fields import Fields,KEYS
from fit_state import device
from seven_bank import HERE,V5,ROLES
from dataset_v5 import iterdata
from issue_controls import ControlSuite
from train_controls import data
from score_controls import EXTERNAL

def audit_cost():
    device();torch.set_num_threads(1)
    (raw,_)=next(iter(iterdata('source_selection')))
    x,b,v=[raw[k][:1].cuda() for k in ('x','b','v')]
    bank=Fields();suite=ControlSuite();fields=bank(x,b,v);z=torch.stack([fields[k] for k in KEYS],2)
    runs={'seven_fields':lambda:bank(x,b,v),'seven_global':lambda:suite.from_fields(x,z)['seven_global']}
    runs['seven_global']=lambda:(z*suite.coeffs.view(1,1,7,1,1,1)).sum(2)
    runs.update({k:(lambda head=head:head(x,z)) for k,head in suite.heads.items()})
    runs['full_suite_including_bank']=lambda:suite.from_fields(x,bank(x,b,v))
    timing={}
    with torch.inference_mode():
        for k,fn in runs.items():
            for _ in range(5):fn()
            torch.cuda.synchronize()
            ts=[]
            for _ in range(30):
                t=time.perf_counter();fn();torch.cuda.synchronize();ts.append(1000*(time.perf_counter()-t))
            timing[k]=dict(median_ms=np.median(ts),p90_ms=np.percentile(ts,90),repetitions=30)
    (HERE/'issue_cost.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(0),batch=1,scope='physical inputs ready, shared GPU wall-clock, native/strong direct excluded',times=timing,counts={k:sum(p.numel() for p in n.parameters()) for k,n in suite.heads.items()}),indent=2)+'\n')

def summarize():
    all_frames=[];pairs=[]
    rng=np.random.default_rng(4321)
    for role in (*ROLES,*EXTERNAL):
        path=HERE/f'{role}_perfile.csv.gz'
        if not path.exists():continue
        df=pd.read_csv(path);all_frames.append(df)
        for dom,ds in df.groupby('domain'):
            wide=ds.pivot(index='file',columns='method',values='mse')
            n=len(wide);resample=rng.integers(0,n,size=(4096,n))
            for ref in ['A','B','seven_global','seven_activity_42','seven_spatial_42','seven_band_42']:
                for name in wide.columns:
                    if name==ref:continue
                    den=wide[ref].values;val=wide[name].values
                    gain=100*(1-val.mean()/den.mean())
                    interval=np.percentile(100*(1-val[resample].mean(1)/den[resample].mean(1)),[2.5,97.5])
                    pairs.append(dict(role=role,domain=dom,n_files=n,baseline=ref,candidate=name,gain_percent=gain,pair_wins=int((val<den).sum()),lower=interval[0],upper=interval[1]))
    pd.DataFrame(pairs).to_csv(HERE/'file_pairing.csv.gz',index=False)
    df=pd.concat(all_frames)
    by=df.groupby(['role','domain','method']).mean(numeric_only=True).reset_index()
    vv=[]
    for status,(r,s) in [('fit',ROLES[:2]),('selection',ROLES[2:])]:
        vals=[by[by.role==k].groupby('method')[['mse','dynamic','mean_field','lag1','lag4','first','late']].mean() for k in [r,s]]
        vv.append(((vals[0]+vals[1])/2).assign(scope=status))
    (pd.concat(vv).reset_index()).to_csv(HERE/'weighted_source_summary.csv',index=False)
    # Each original file is an independent unit; cadence rows average the registered windows of that file and rate.
    cc=[]
    for role in ('confirmation','replication'):
        p=HERE/f'{role}_raw.csv.gz'
        if p.exists():
            d=pd.read_csv(p).groupby(['role','domain','file','rate','method'])[['mse','dynamic','lag1','lag4','first','late']].mean().reset_index()
            cc.append(d.groupby(['role','domain','rate','method'])[['mse','dynamic','lag1','lag4','first','late']].mean().reset_index())
    if cc:pd.concat(cc).to_csv(HERE/'opened_by_cadence.csv',index=False)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('run',choices=['cost','summary']);cfg=a.parse_args()
    if cfg.run=='cost':audit_cost()
    else:summarize()
