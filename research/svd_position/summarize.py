"""Publish numeric per-track and training evidence with paired trajectory intervals."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from research.residual_20to20.data import digest
from research.structured_residual.core import SOURCE_PROTOCOL
from .losses import ARMS, PROTOCOL as P
from .train import publish_json


def bootstrap(ref, method, pct=True):
    """Cluster bootstrap with one draw per original physical trajectory."""
    ids = np.random.default_rng(P['bootstrap_seed']).integers(len(ref),size=(P['bootstrap_draws'],len(ref)))
    if pct:
        convert = lambda a,b: 100*(1-a/np.maximum(b,1e-30))
    else:
        convert = lambda a,b: a-b
    effect = convert(method.mean(0),ref.mean(0))
    distribution = convert(method[ids].mean(1),ref[ids].mean(1))
    lo,hi = np.quantile(distribution,[.025,.975],axis=0)
    return effect,lo,hi


def runs(run, output, fit_cases, selection_cases):
    """Separate complete step records, compact receipts and selection trajectories."""
    for dirname in ('training',):
        (output/dirname).mkdir(parents=True,exist_ok=True)
    registry, selection = [], []
    steps, receipts = {}, {}
    for path in sorted((run/'receipts').glob('*.json')):
        rec = json.loads(path.read_text())
        source = run/'traces'/f'{rec["id"]}.csv.gz'
        if digest(source)!=rec['trace_sha256']:
            raise ValueError(source)
        with gzip.open(source,'rt') as file:
            trace = list(csv.DictReader(file))
        if len(trace)!=rec['steps_written'] or [int(r['step']) for r in trace]!=list(range(1,len(trace)+1)):
            raise ValueError(f'Missing optimizer updates in {source}')
        identity = dict(id=rec['id'],seed=rec['seed'],arm=rec['arm'],mode=rec['mode'],
                        phase=rec['id'].split('.')[0],position=ARMS.get(rec['arm'],(2,'time'))[0],
                        loss=ARMS.get(rec['arm'],(2,'time'))[1],rho=rec.get('rho'),lambda_value=rec.get('lambda'),
                        validation_mse=rec['validation_mse'],status=rec['status'],steps=len(trace))
        if rec['arm']=='B':
            identity.update(position=0,loss='none')
        val = {k:np.asarray(v) for k,v in rec.pop('validation').items()}
        val['mse'] = val['mse'].reshape(len(selection_cases),2,20)
        for i,key in enumerate(selection_cases):
            for j,ch in enumerate(('u','v')):
                for lead in range(20):
                    selection.append({**identity,'track':key['file'],'start':key['start'],'channel':ch,
                                      'lead':lead+1,**{k:v[i,j,lead] for k,v in val.items()}})
        group = f"{identity['phase']}-P{identity['position']}"
        identity['trace_file'] = f'training/{group}.csv.gz'
        for row in trace:
            if row['clip_before']:
                norm = float(row['clip_before'])
                row['clip_after_bound'] = row['clip_after']
                row['clip_after'] = norm*min(1.,P['gradient_clip']/(norm+1e-6))
            steps.setdefault(group, []).append({**row,**{key:identity[key] for key in ('phase','position','loss')}})
        registry.append(identity)
        rec['fit_window_count'] = len(fit_cases)
        rec['selection_window_count'] = len(selection_cases)
        receipts[rec['id']] = rec
    publish_json(output/'receipts.json',receipts)
    for group, trace in steps.items():
        pd.DataFrame(trace).to_csv(output/'training'/f'{group}.csv.gz',index=False,
                                   compression={'method':'gzip','mtime':0})
    for name in ('extension.json','selected.json','freeze.json','run.json'):
        shutil.copyfile(run/name,output/name)
    pd.DataFrame(registry).to_csv(output/'registry.csv',index=False)
    pd.DataFrame(selection).to_csv(output/'selection_scores.csv.gz',index=False,
                                  compression={'method':'gzip','mtime':0})
    publish_json(output/'fit_cases.json',fit_cases)
    publish_json(output/'selection_cases.json',selection_cases)
    calibration_idx = []
    for path in sorted((run/'calibration').glob('*.json')):
        packet = json.loads(path.read_text())
        for row in packet['records']:
            arrays = {k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()}
            calibration_idx.append({'calibration':path.stem,'multiplier':packet['multiplier'],
                                    'warm_sha256':packet['warm_sha256'],**arrays})
    pd.DataFrame(calibration_idx).to_csv(output/'calibration_batches.csv.gz',index=False,
                                        compression={'method':'gzip','mtime':0})
    index = pd.DataFrame(registry)
    control = index.query("phase=='screen' and arm=='B'").iloc[0]
    pre = pd.read_csv(output/control.trace_file)
    control_at_pressure = pre.loc[pre.step==P['pressure_steps']+1,'validation_physical_mse_pre_update'].item()
    subset = index[index.phase.isin(('screen','extended'))].copy()
    subset['reference_mse'] = np.where(subset['mode']=='fixed',control_at_pressure,control.validation_mse)
    subset['same_step_gain_pct'] = (100*(1-subset.validation_mse/subset.reference_mse)).where(subset.status=='ok')
    subset.to_csv(output/'screen_grid.csv',index=False)


def evaluation(input_dir, out):
    shards = sorted((input_dir/'tracks').glob('*.csv.gz'))
    if len(shards)!=12:
        raise ValueError(f'Expected 12 complete original test tracks, found {len(shards)}')
    data = pd.concat([pd.read_csv(path) for path in shards],ignore_index=True)
    methods = data[['method','seed']].drop_duplicates()
    coverage = data.groupby(['file','method','seed']).lead.count()
    if len(coverage)!=12*len(methods) or not coverage.eq(40).all():
        raise ValueError('Missing method/trajectory/channel/lead coverage')
    data.to_csv(out/'test_by_track_lead_channel.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    tracked=data.groupby(['method','file','lead','channel'],as_index=False).mean(numeric_only=True)
    comparisons=[]
    seeds=[]
    keys=set(tracked.method)
    baseline='B.rho.0'
    pairs=[(key,ref) for key in sorted(keys) for ref in ('Native','SimpleRes','SimpleRes-cal',baseline) if key!=ref]
    pairs.extend((key,key.replace('.projected.','.rho.')) for key in keys if '.projected.' in key)
    sub,=sorted(k for k in keys if k.startswith('P2-sub'))
    time,=sorted(k for k in keys if k.startswith('P2-time'))
    pairs.extend([(sub,time),(time,sub)])
    for key,ref in pairs:
        left=tracked[tracked.method==ref].pivot(index='file',columns=['lead','channel'],values='mse')
        right=tracked[tracked.method==key].pivot(index='file',columns=['lead','channel'],values='mse')
        for lead in [0,*range(1,21)]:
            a,b=[(t if lead==0 else t.xs(lead,level=0,axis=1)).mean(axis=1).to_numpy() for t in (left,right)]
            effect,lo,hi=bootstrap(a,b)
            comparisons.append(dict(method=key,reference=ref,lead=lead,mse=b.mean(),reference_mse=a.mean(),
                                    gain_pct=effect,lower95=lo,upper95=hi,better_tracks=int((b<a).sum()),tracks=len(a)))
        for seed in sorted(data[data.method==key].seed.unique()):
            matched=data[(data.method==ref)&(data.seed==seed)]
            if matched.empty:
                matched=data[data.method==ref]
            a=matched.groupby('file').mse.mean().to_numpy()
            b=data[(data.method==key)&(data.seed==seed)].groupby('file').mse.mean().to_numpy()
            effect,lo,hi=bootstrap(a,b)
            seeds.append(dict(method=key,reference=ref,seed=seed,mse=b.mean(),reference_mse=a.mean(),
                              gain_pct=effect,lower95=lo,upper95=hi,better_tracks=int((b<a).sum())))
    pd.DataFrame(comparisons).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(seeds).to_csv(out/'paired_seed.csv',index=False)
    tracked.groupby(['method','lead','channel']).mean(numeric_only=True).to_csv(out/'test_by_lead_channel.csv')
    tracked.groupby('method').mean(numeric_only=True).to_csv(out/'test_metrics.csv')
    manifest = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    publish_json(out/'coverage.json',{'records':manifest,'windows':sum(row['frames']-39 for row in manifest),
                 'methods_by_seed':len(methods),'split':'historical test',
                 'historical_protocol_sha256':digest(SOURCE_PROTOCOL)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('eval',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    import torch
    args.output.mkdir(parents=True,exist_ok=True)
    train, val=(torch.load(args.cache/f'{name}.pt',map_location='cpu')['cases'] for name in ('fit','selection'))
    runs(args.run,args.output,train,val)
    evaluation(args.eval,args.output)


if __name__=='__main__':
    main()
