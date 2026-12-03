"""Freeze validation decisions before reading confirmation fields."""
import argparse
import csv
import gzip
import hashlib
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from ..dy_residual.data import published_simple
from ..dy_residual.evaluate import calls, score_model
from ..dy_residual.train import load_model, valid_mse
from ..residual_20to20.data import predict_native
from ..structured_residual.core import Native
from .common import OUT, ROOT, SEEDS, SCHEDULE, RELEASE, cache, digest, read_json, save_json, setup, source, write
from .rounds import measure
from .train import ARMS

PROTOCOL = read_json(ROOT/'protocol.json')
REGISTRY = ROOT.parents[1]/'metadata/manifest.json'
OLD = ['Backbone','C0','SimpleRes','IF-single','DY-path-joint','B-final']
PHASE = 'formal'


def model_for(method,seed):
    one = torch.ones((1,2,1,1,1),device='cuda')
    if method == 'Backbone':
        return None, one*0, one, None
    if method == 'C0':
        m,mu,sd,_ = published_simple(seed,'cuda')
        return m,mu,sd,None
    if method == 'B-final-joint':
        model = source(seed,'DY-path-joint',fixed=600)
    elif method in OLD:
        previous = 'DY-path-frozen-I' if method=='B-final' else method
        model = source(seed,previous,fixed=600 if method in ('B-final','SimpleRes') else None)
    else:
        p = OUT/PHASE/str(seed)/(method+'.pt')
        assert digest(p)==read_json(p.with_suffix('.json'))['checksum']
        model=load_model(p, method,'cuda')
    schedule = None if method=='SimpleRes' else ([0] if method in ('IF-single','B-single') else SCHEDULE)
    return *model, schedule


def cohorts():
    occupied = {r['sha256_first200'] for role in ('fit','selection','assessment')
                for r in read_json(RELEASE/f'cache-{role}.json')['cases']}
    files = read_json(REGISTRY)['files']
    result = {}
    allocated=set(occupied)
    for label,roles in [('cross_Re',('test','calibration')),('same_Re',('train',))]:
        rows = sorted((r for role in roles for r in files[role] if r['sha256_first200'] not in occupied
                       and r['frames']>=260),key=lambda r:r['file'])
        for row in rows:
            assert row['sha256_first200'] not in allocated
            allocated.add(row['sha256_first200'])
        result[label]=rows
    return result


def joint_eligible():
    paired=[]
    for seed in SEEDS:
        val=read_json(OUT/PHASE/str(seed)/'B-each.json')['validation']
        old=read_json(RELEASE/PHASE/str(seed)/'fit.json')['methods']['DY-path-frozen-I']
        paired.append((val,old['candidates'][-1]['validation_mse20']))
    new,old=np.array(paired).T
    return bool((new<old).all() and new.mean()<0.9975*old.mean())


def freeze():
    methods=OLD+list(ARMS)
    if joint_eligible():
        methods.extend(['B-each-joint','B-final-joint'])
    values,_ = cache('selection')
    decisions={}
    for m in methods:
        scores=[]
        for seed in SEEDS:
            model,mu,sd,sched=model_for(m,seed)
            mse = ((values[1]-values[2]).square().double().mean().item() if model is None else
                   valid_mse(model,values,mu,sd,sched))
            scores.append(mse)
        decisions[m]=scores
    checksums={str(p.relative_to(ROOT)):digest(p) for p in [*ROOT.glob('*.py'),ROOT/'protocol.json']}
    lock=dict(parent=PROTOCOL['parent'], scores=decisions, seeds=SEEDS, cohorts=cohorts(),
              deploy=min(methods,key=lambda k:np.mean(decisions[k])), hashes=checksums,
              checkpoints={str(p.relative_to(OUT)):digest(p) for p in OUT.glob('formal/*/*.pt')},
              joint_eligible=joint_eligible(), prior_freeze=digest(RELEASE/'freeze.json'))
    if (OUT/'lock.json').exists() and read_json(OUT/'lock.json')!=lock:
        raise ValueError('Frozen choices changed')
    save_json(OUT/'lock.json',lock)
    print('frozen',lock['deploy'],{k:len(v) for k,v in lock['cohorts'].items()})


def confirmation(rows):
    raw=Path(os.environ['DIPRED_DATA_ROOT'])
    cases, fields=[],[]
    for row in rows:
        with h5py.File(raw/row['file'],'r') as f:
            first=np.stack([f[c][:200,::2,::2] for c in ('u','v')]).astype(np.float32)
            assert hashlib.sha256(first.tobytes()).hexdigest()==row['sha256_first200']
            for start in PROTOCOL['assessment_starts']:
                x=np.stack([f[c][start:start+40,::2,::2] for c in ('u','v')]).astype(np.float32)
                assert x.shape==(2,40,32,64) and np.isfinite(x).all()
                cases.append(dict(**row,start=start,slice_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
                fields.append(torch.from_numpy(x))
    h,y = torch.stack(fields).cuda().split(20,2)
    native=Native()
    return (h,predict_native(native,h.contiguous()),y),cases


def score():
    lock=read_json(OUT/'lock.json')
    assert all(digest(ROOT/k)==v for k,v in lock['hashes'].items())
    assert all(digest(OUT/k)==v for k,v in lock['checkpoints'].items())
    costs=[]
    for role in ('selection','assessment','cross_Re','same_Re'):
        values,cases = cache(role) if role in ('selection','assessment') else confirmation(lock['cohorts'][role])
        save_json(OUT/(role+'-cases.json'),cases)
        with gzip.open(OUT/(role+'.csv.gz'),'wt',newline='') as handle:
            writer=None
            for method in lock['scores']:
                for seed in SEEDS:
                    model,mu,sd,sched = model_for(method,seed)
                    tags=dict(role=role,method=method,seed=seed)
                    rows=measure(values,cases,model,mu,sd,sched,tags)
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
                        writer.writeheader()
                    writer.writerows(rows)
                    if role=='selection' and model is not None:
                        _,timing=score_model(model,values,mu,sd,sched,'cuda',True)
                        costs.append(dict(method=method,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                                          **calls(sched),ms_per_window=timing['ms_per_window']))
        print('scored',role,len(cases),flush=True)
    write('latency.csv',costs)


if __name__=='__main__':
    setup()
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('freeze','score'))
    args=parser.parse_args()
    (freeze if args.action=='freeze' else score)()
