"""Fixed role allow-list. V5 confirmation/replication are previously opened development roles."""
import argparse
import csv
import gzip
import json
import numpy as np
import pandas as pd
import torch
from seven_bank import HERE,V5,ROLES
from dataset_v5 import iterdata
from fields import Fields,KEYS
from issue_controls import ControlSuite
from train_controls import data,batches,weights
from fit_state import device
from state_data import file_hash
EXTERNAL=('confirmation','replication','confirm','reserve','foil','settings','paired')

def external(role):
    if role not in EXTERNAL:raise ValueError(role)
    if role in ('confirmation','replication'):
        ledger=json.loads((V5/f'{role}_lineage.json').read_text())
        keep={(r['domain'],r['file']) for r in ledger['files'] if r['unique']}
    else:
        ledger=pd.read_csv(V5.parent/'transferable_residuals/field_file_lineage.csv')
        keep={(r.split,r.file) for r in ledger.itertuples() if r.phase==role and r.unique_content_in_sequence}
    bank=Fields()
    for raw,rows in iterdata(role):
        ii=[i for i,r in enumerate(rows) if (r['domain'],r['file']) in keep]
        if not ii: continue
        x,b,v,y=(raw[k][ii].cuda() for k in ('x','b','v','y'))
        fs=bank(x,b,v)
        yield x,torch.stack([fs[k] for k in KEYS],2),y,[rows[i] for i in ii]

def parts(role):
    if role not in ROLES:
        yield from external(role);return
    ds=data(role)
    for i in range(0,len(ds['rows']),8):
        ix=slice(i,i+8)
        yield (*batches(ds,ix),ds['rows'][ix])

@torch.inference_mode()
def run(role,config):
    nets={seed:ControlSuite(seed,arms) for seed,arms in config.items()}
    data_rows=[];raw_leads=[]
    for x,bank,y,rows in parts(role):
        ps=dict(zip(KEYS,bank.unbind(2)))
        ps['equal7']=bank.mean(2)
        for seed,net in nets.items():
            for k,p in net.from_fields(x,bank).items():
                if k=='seven_global':ps[k]=p
                else:ps[f'{k}_{seed}']=p
        oracle=(bank-y.unsqueeze(2)).square().mean((1,3,4,5)).argmin(1)
        ps['oracle_window_offline']=bank[torch.arange(len(bank),device=x.device),:,oracle]
        for name,p in ps.items():
            err=p-y
            lead=err.square().mean((1,3,4))
            mean=err.mean(2,True)
            delta=p-ps['A']
            resid=y-ps['A']
            fluct=p-p.mean(2,True)
            truefl=y-y.mean(2,True)
            avg=lambda field:field.flatten(1).mean(1)
            vals=torch.stack([lead.mean(1),lead[:,0],lead[:,:5].mean(1),lead[:,-5:].mean(1),avg(mean.square()),avg((err-mean).square()),avg((err[:,:,1:]-err[:,:,:-1]).square()),avg((err[:,:,4:]-err[:,:,:-4]).square()),avg(delta*resid),avg(delta.square()),avg(fluct.square()),avg(fluct*truefl)/(avg(fluct.square())*avg(truefl.square())).clamp_min(1e-28).sqrt()],1).cpu().numpy()
            names=['mse','first','early','late','mean_field','dynamic','lag1','lag4','dot_vs_A','energy_vs_A','fluctuation','fluct_corr']
            for i,r in enumerate(rows):
                meta=dict(role=role,domain=r['domain'],file=r['file'],origin=r['origin'],rate=r['rate'],group=r['group'],method=name)
                data_rows.append(dict(meta,**dict(zip(names,vals[i]))))
                raw_leads.append(dict(meta,**dict(zip([f't{k:02}' for k in range(1,21)],lead[i].cpu().tolist()))))
    frame=pd.DataFrame(data_rows)
    assert len(frame)>0,role
    frame.to_csv(HERE/f'{role}_raw.csv.gz',index=False)
    pd.DataFrame(raw_leads).to_csv(HERE/f'{role}_leads.csv.gz',index=False)
    f=frame.groupby(['role','domain','method','file'])[names].mean().reset_index()
    out=f.groupby(['role','domain','method'])[names].mean()
    out['n_files']=f.groupby(['role','domain','method']).size()
    out.to_csv(HERE/f'{role}_absolute.csv')
    f.to_csv(HERE/f'{role}_perfile.csv.gz',index=False)
    print(role,'windows',sum(frame.method=='A'),'files',f.groupby(['domain','file']).size().size,flush=True)
    return out

def lock(config):
    paths=[HERE/f'control_{arm}_{seed}.pt' for seed,arms in config.items() for arm in arms]
    paths+=[HERE/'global_weights.json',HERE/'stack_heads.py',HERE/'issue_controls.py',HERE/'train_controls.py',HERE/'fields.py',HERE/'seven_bank.py',HERE/'score_controls.py']
    paths += [HERE/f'{role}_identity.json' for role in ROLES]
    return {p.name:file_hash(p) for p in paths}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('roles',nargs='+',choices=ROLES+EXTERNAL);a.add_argument('--extra',nargs='*',default=[]);a.add_argument('--freeze',action='store_true');o=a.parse_args()
    conf={42:['activity','spatial','band']}
    for s in o.extra:
        arm,seed=s.split(':');conf.setdefault(int(seed),[]).append(arm)
    inputs=lock(conf);file=HERE/'seven_lock.json'
    if o.freeze:
        if any(r not in ROLES for r in o.roles):raise ValueError('Freeze all deployed heads before running an old external comparison')
        file.write_text(json.dumps(dict(config=conf,artifacts=inputs),indent=2)+'\n')
    if any(r not in ROLES for r in o.roles):
        frozen=json.loads(file.read_text())
        assert inputs==frozen['artifacts'] and {str(k):v for k,v in conf.items()}==frozen['config']
    device();torch.set_num_threads(1)
    for role in o.roles:run(role,conf)
