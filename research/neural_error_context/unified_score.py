"""Predeclared field and query evaluation; preserves legal grouping by original trajectory."""
import argparse
import gzip
import json
import pandas as pd
import torch
from dataset_v5 import ROOT,iterdata,file_hash
from unified_field import Unified
from physical_metrics import rows
from fit_state import device
from common import legal
from evaluate_v2 import Evaluator
from scoring import empirical_crps
from queries import query
from budget_lib import restored as wide_restore
from transport import draw

def bank(cfg,labels):
    return Unified(cfg.get('track','multi'),labels)

def read_cfg(role):
    cfg=json.loads((ROOT/f'freeze_{role}.json').read_text())
    for path,expected in cfg['files'].items():
        if file_hash(ROOT/path)!=expected:raise RuntimeError('Frozen identity mismatch at '+path)
    return cfg

def stream(dst,df,first):
    df.to_csv(dst,header=first,index=False)

@torch.inference_mode()
def run(role,kind,devcfg=None):
    device()
    if devcfg:
        if role in ('confirmation','replication'):raise ValueError('prospective roles require hash lock')
        cfg=json.loads((ROOT/devcfg).read_text())
    else:cfg=read_cfg(role)
    labels=cfg['candidates']
    suite=bank(cfg,labels)
    ev=Evaluator('controlled');law=ev.priors['separable']
    wide=wide_restore('correlated',72,'full',4800) if kind=='law' else None
    dest=ROOT/f'unified_{role}_{kind}.csv.gz';pending=dest.with_suffix('.partial')
    aux=None;offset=0
    if role in ('source_selection','fit','development','historical'):
        from fit_state import load_split
        aux=load_split(role)
    with gzip.open(pending,'wt') as out:
        for j,(raw,meta) in enumerate(iterdata(role)):
            x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')]
            extras={k:raw[k].cuda() for k in ('linear','simple') if k in raw}
            if aux is not None:
                for k in ('linear','simple'):extras[k]=aux[k][offset:offset+len(meta)].cuda()
                assert all(r['file']==a['file'] and r['origin']==a['origin'] for r,a in zip(meta,aux['rows'][offset:offset+len(meta)]));offset+=len(meta)
            preds=suite(x,b,v,extras,cheap=kind=='law')
            s=preds['spectral_history'];q=preds['BIV']
            reference_gap=(q-y).square().flatten(1).mean(1)-(s-y).square().flatten(1).mean(1)
            activity=x.diff(dim=2).square().flatten(1).mean(1)
            persistence=(x-x.mean(2,keepdim=True)).square().flatten(1).mean(1)
            meta=[dict(**r,backbone_gap_oracle=float(a),observed_activity=float(g),observed_variance=float(k)) for r,a,g,k in zip(meta,reference_gap,activity,persistence)]
            if kind=='point':
                frame=[]
                for name,p in preds.items():frame+=rows(meta,name,p,y,s)
            else:
                z=legal(x,b,v);sigma=law.scale(z);gen=torch.Generator(device='cuda').manual_seed(18307+j)
                noise=law.sample(sigma,32,gen)
                paths=draw(wide,z,sigma,noise,4)
                opposite=draw(wide,z,sigma,-noise[:16],4)
                point=v+.5*(paths[:16]+opposite).mean(0)
                ev.out=[];truth=query(y-v)
                def record(name,samples):
                    qdraw=query(samples);lo,hi=torch.quantile(qdraw,samples.new_tensor([.05,.95]),dim=0)
                    ev.scores(meta,name,32,truth,empirical_crps(qdraw,truth),lo,hi)
                record('wide_iid',paths);record('separable',noise)
                # Difference between these two reference laws isolates the impact of residual dependence.
                independent=ev.priors['independent'].sample(sigma,32,torch.Generator(device='cuda').manual_seed(18307+j))
                record('independent',independent)
                for name in cfg['probability_centres']:
                    record(name,noise+(preds[name]-v)[None])
                frame=ev.out
                fn=ROOT/f'unified_{role}_wide.csv.gz'
                pd.DataFrame(rows(meta,'wide_antithetic32',point,y,s)).to_csv(str(fn)+'.partial',compression='gzip',mode='w' if j==0 else 'a',header=j==0,index=False)
            stream(out,pd.DataFrame(frame),j==0)
    pending.replace(dest)
    if kind=='law':
        from pathlib import Path
        Path(str(fn)+'.partial').replace(fn)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('role');ap.add_argument('kind',choices=['point','law']);ap.add_argument('--development-config');a=ap.parse_args();run(a.role,a.kind,a.development_config)
