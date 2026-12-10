"""Score frozen position candidates and historical baselines at all legal origins."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from research.residual_20to20.data import digest
from research.residual_20to20.run import load_model
from research.structured_residual.core import SOURCE_PROTOCOL, correction
from .losses import PROTOCOL as P
from .model import load_position
from .train import publish_json

OLD = Path('reports/residual_research/statistics/shrinkage_freeze.json')
STATE = {}
METRICS = ('mse','native','q','a','cosine','mse_calibrated','net','relative_l2')


def asymptotic_scale(row):
    return float(np.clip(np.mean(row['a'],dtype=np.float64) /
                        max(np.mean(row['q'],dtype=np.float64),1e-30),0.,1.))


def freeze(run, cache):
    plan_path = run/'selected.json'
    plan = json.loads(plan_path.read_text())
    audit = run/'run.json'
    checked = json.loads(audit.read_text())
    if plan['run_sha256'] != digest(audit):
        raise ValueError('Changed selection plan dependencies')
    trained = {}
    for seed in P['seeds']:
        for arm,level,mode in plan['arms']:
            name = f'full.{seed}.{arm}.{mode}.{level:g}'
            path = run/'receipts'/f'{name}.json'
            record = json.loads(path.read_text())
            if record['status']!='ok' or record['steps_written'] != P['full_steps']:
                if arm=='B':
                    raise ValueError(f'Matched control incomplete: {name}')
                continue
            trained[name] = {'method':f'{arm}.{mode}.{level:g}','seed':seed,'scale':asymptotic_scale(record['validation']),
                             'weights_sha256':record['weights_sha256'],'record_sha256':digest(path),
                             'lambda':record['lambda'],'rho':record['rho']}
    prior = json.loads(OLD.read_text())
    if prior['selection_sha256'] != checked['selection_sha256']:
        raise ValueError('Original amplitude calibration used a different selection set')
    legacy = {k:{'checkpoint_sha256':prior['weights_sha256'][k],
                 'scale': prior['coefficients'][k]['constant']} for k in prior['weights_sha256']}
    record = {'plan_sha256':digest(plan_path),'run_sha256':digest(audit),'baseline':legacy,
              'test_protocol_sha256':digest(SOURCE_PROTOCOL),'trained':trained,
              'expected_formal':len(P['seeds'])*len(plan['arms']),
              'test_cache_audit_sha256':digest(cache/'replay_audit.json')}
    path = run/'freeze.json'
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError('An existing frozen evaluation has different weights')
    publish_json(path,record)
    return record


def initialize(run, cache, threads, device='cpu', methods=None):
    torch.set_num_threads(threads)
    receipt = json.loads((run/'freeze.json').read_text())
    if digest(run/'selected.json') != receipt['plan_sha256'] or digest(SOURCE_PROTOCOL)!=receipt['test_protocol_sha256']:
        raise ValueError('Frozen test protocols changed')
    models = {}
    for seed, row in receipt['baseline'].items():
        path = cache/'archive'/'trained'/seed/'C0'/'model.pt'
        if digest(path) != row['checkpoint_sha256']:
            raise ValueError(f'Changed original C0: {seed}')
        for name, gain in [('SimpleRes',1.),('SimpleRes-cal',row['scale'])]:
            if methods is None or (name,int(seed)) in methods:
                models[(name,int(seed))] = ('legacy',load_model(path,device),gain,row['scale'])
    for name,row in receipt['trained'].items():
        key = (row['method'],row['seed'])
        if methods is not None and key not in methods:
            continue
        path = run/'weights'/f'{name}.pt'
        if digest(path) != row['weights_sha256']:
            raise ValueError(f'Changed position weight: {name}')
        models[key] = ('position',load_position(path,device),1.,row['scale'])
    STATE['models'] = models


def read_source(record, cache, raw):
    name = Path(record['file']).with_suffix('.npz')
    path = cache/'historical-test'/name
    old = json.loads(Path('reports/residual_research/statistics/full_test_coverage.json').read_text())
    prior = next(r for r in old if r['file']==record['file'])
    if digest(path) != prior['baseline_npz_sha256']:
        raise ValueError(f'Changed cached historical prediction: {name}')
    with np.load(path,allow_pickle=False) as source:
        starts, pred = source['starts'],source['base']
        metadata = json.loads(str(source['metadata']))
    if not np.array_equal(starts,np.arange(record['frames']-39)) or metadata!=prior['source']:
        raise ValueError(f'Misaligned historical prediction: {name}')
    with h5py.File(raw/record['file'],'r') as view:
        fld = np.stack([view[key][:,::2,::2] for key in ('u','v')])
    if hashlib.sha256(fld.tobytes()).hexdigest()!=metadata['downsampled_sha256']:
        raise ValueError(f'Changed physical HDF5 source: {name}')
    return torch.tensor(starts),torch.from_numpy(pred),torch.from_numpy(fld).float()


def predict(item, history, base, features=False):
    family, model, amplitude, calibration = item
    if family=='legacy':
        head, mean, scale = model
        return correction(head,history,history,base,mean,scale)*amplitude,None,None
    if features:
        return model(history,base,features=True)
    return model(history,base),None,None


def moments(base, gt, delta, alpha):
    residual = gt-base
    before = residual.square().mean((-2,-1))
    current = ((base+delta)-gt).square().mean((-2,-1))
    q = delta.square().mean((-2,-1))
    a = (delta*residual).mean((-2,-1))
    norm = (before*q).sqrt()
    cosine = torch.where(norm>0, a/norm.clamp_min(1e-30), torch.zeros_like(a))
    calibrated = ((base+delta*alpha)-gt).square().mean((-2,-1))
    relative = (current / gt.square().mean((-2,-1)).clamp_min(1e-30)).sqrt()
    return torch.stack((current,before,q,a,cosine,calibrated,before-current,relative),-1)


def write_rows(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as zipped:
        with io.TextIOWrapper(zipped,encoding='utf-8',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


@torch.no_grad()
def track_score(args):
    record,cache,raw,output,batch = args
    starts,bases,fields = read_source(record,cache,raw)
    offsets = torch.arange(40)
    keys = [('Native',0),*STATE['models']]
    data = {key: [] for key in keys}
    for ids,base in zip(starts.split(batch),bases.split(batch)):
        history,gt = fields[:,ids[:,None]+offsets].transpose(0,1).contiguous().split(20,dim=2)
        data[('Native',0)].append(moments(base,gt,torch.zeros_like(base),0.).numpy())
        for key,item in STATE['models'].items():
            delta,_,_ = predict(item,history,base)
            gamma = 1. if key[0]=='SimpleRes-cal' else item[-1]
            data[key].append(moments(base,gt,delta,gamma).numpy())
    rows = []
    raw_data = {name+'@'+str(seed):np.concatenate(data[(name,seed)]) for name,seed in keys}
    baseline = {seed:raw_data[f'SimpleRes@{seed}'][...,0].mean(0,dtype=np.float64) for seed in P['seeds']}
    for name,seed in keys:
        obs = raw_data[f'{name}@{seed}']
        if obs.shape != (len(starts),2,20,len(METRICS)) or not np.isfinite(obs).all():
            raise ValueError(f'Invalid prediction error array: {name}/{seed}')
        sm = obs.mean(0,dtype=np.float64)
        for ch in range(2):
            for lead in range(20):
                row = dict(zip(METRICS,sm[ch,lead]))
                previous = baseline[seed][ch,lead] if seed else np.mean([b[ch,lead] for b in baseline.values()])
                rows.append(dict(file=record['file'], group=record['group'], aoa=record['aoa'],
                                 origins=len(starts),method=name,seed=seed,lead=lead+1,channel=('u','v')[ch],
                                 **row, native_gain_pct=100*(1-row['mse']/row['native']),
                                 simple_gain_pct=100*(1-row['mse']/previous)))
    stem = Path(record['file']).stem
    write_rows(output/'tracks'/f'{stem}.csv.gz',rows)
    # The exact per-origin records remain local and independently audit field exports.
    name = output/'per_origin'/f'{stem}.npz'
    with name.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream,starts=starts.numpy(), metrics=METRICS,**raw_data)
    name.with_suffix('.tmp').replace(name)
    return stem,len(rows),len(starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','score'))
    parser.add_argument('run',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--batch',type=int,default=32)
    args = parser.parse_args()
    if args.mode=='freeze':
        record = freeze(args.run,args.cache)
        print(len(record['trained']),record['expected_formal'],flush=True)
        return
    if not (args.run/'freeze.json').exists():
        raise ValueError('Freeze the experiment before reading historical labels')
    for d in ('tracks','per_origin'):
        (args.output/d).mkdir(parents=True,exist_ok=True)
    records = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    inputs = [(r,args.cache,args.data,args.output,args.batch) for r in records]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,
                             initargs=(args.run,args.cache,args.threads)) as pool:
        for result in pool.map(track_score,inputs):
            print(*result,flush=True)


if __name__=='__main__':
    main()
