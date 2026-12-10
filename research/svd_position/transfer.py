"""Gate and evaluate frozen candidates on other geometry and autonomous feedback."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from research.residual_20to20.data import digest, predict_native
from research.structured_residual.core import Native, SOURCE_PROTOCOL
from .evaluate import METRICS, STATE, initialize, moments, predict
from .losses import PROTOCOL as P
from .summarize import bootstrap
from .train import publish_json

STARTS = (0,200,400,600)
CYLINDER = Path('Corrector-no-gt/complement/results/data_forced_test.json')


def eligible(stats):
    table=pd.read_csv(stats/'paired.csv')
    seed=pd.read_csv(stats/'paired_seed.csv')
    validation=pd.read_csv(stats/'registry.csv').query("phase=='full'").copy()
    validation['method'] = validation.id.str.split('.',n=2).str[-1]
    val=validation.groupby('method').validation_mse.mean()
    candidates=table.query("reference=='B.rho.0' and lead==0").set_index('method')
    rows={}
    for name,value in candidates.iterrows():
        if not name.startswith('P'):
            continue
        v=seed[(seed.method==name)&(seed.reference=='B.rho.0')]
        selection=100*(1-val.loc[name]/val.loc['B.rho.0'])
        rows[name]={'validation_gain_pct':float(selection),'historical_gain_pct':value.gain_pct,
                   'historical_lower95':value.lower95,'seed_gains':v.gain_pct.tolist(),
                   'eligible':bool(selection>0 and value.lower95>0 and len(v)==3 and v.gain_pct.gt(0).all())}
    return rows


def compact(rows,out,name):
    fields=pd.DataFrame(rows)
    if name=='autonomous_180':
        variants=out/'autonomous_180'
        variants.mkdir(exist_ok=True)
        for group, cohort in fields.groupby('group'):
            cohort.to_csv(variants/f'group_{group}.csv.gz',index=False,
                          compression={'method':'gzip','mtime':0})
    else:
        fields.to_csv(out/f'{name}_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    merged=fields.groupby(['method','trajectory','window']).mse.mean().unstack('method')
    output=[]
    for view in [0,*sorted(fields.window.unique())]:
        subset=merged.groupby(level='trajectory').mean() if view==0 else merged.xs(view,level='window')
        for method in [col for col in subset if col!='Native']:
            for ref in ('Native','B.rho.0'):
                if method==ref:
                    continue
                a,b=subset[ref].to_numpy(),subset[method].to_numpy()
                e,l,h=bootstrap(a,b)
                output.append(dict(method=method,reference=ref,window=view,tracks=len(a),
                                   mse=b.mean(),ref_mse=a.mean(),gain_pct=e,lower95=l,upper95=h))
    pd.DataFrame(output).to_csv(out/f'{name}_paired.csv',index=False)


def rows_for(y,p,c,case,origins,method,seed,window=1,base=None):
    e=(y-p).square().mean((-2,-1)).cpu().numpy()
    q=c.square().mean((-2,-1)).cpu().numpy()
    cross=(c*(y-(p-c if base is None else base))).mean((-2,-1)).cpu().numpy()
    return [dict(trajectory=case['file'],group=case.get('group',case['re']),method=method,seed=seed,
                 origin=start,window=window,lead=lead+20*(window-1)+1,
                 channel='uv'[ch],mse=e[i,ch,lead],q=q[i,ch,lead],a=cross[i,ch,lead])
            for i,start in enumerate(origins) for ch in range(2) for lead in range(20)]


@torch.no_grad()
def geometry(native,cylinder_cache,out):
    rows=[]
    metadata=[]
    for case in json.loads(CYLINDER.read_text()):
        relative=Path(case['domain'])/case['kind']/(Path(case['file']).stem+'.npy')
        path=cylinder_cache/relative
        if digest(path)!=case['sha256']:
            raise ValueError(f'Changed measured cylinder record: {path}')
        fields=np.load(path,mmap_mode='r')
        starts=(0,2770)
        paired=np.stack([fields[:,start:start+40] for start in starts])
        if paired.shape!=(2,2,40,32,64) or not np.isfinite(paired).all():
            raise ValueError('Incomplete cylinder observations')
        h,y=torch.from_numpy(paired).cuda().split(20,dim=2)
        forecast=predict_native(native,h)
        zero=torch.zeros_like(y)
        rows.extend(rows_for(y,forecast,zero,case,starts,'Native',0,base=forecast))
        for (method,seed),item in STATE['models'].items():
            c,_,_=predict(item,h,forecast)
            rows.extend(rows_for(y,forecast+c,c,case,starts,method,seed,base=forecast))
        metadata.append({'trajectory':case['file'],'sha256':case['sha256'],'start':starts,'dt':case['dt']})
        print('geometry',case['file'],flush=True)
    compact(rows,out,'controlled_cylinder')
    publish_json(out/'controlled_cylinder_sources.json',{'manifest_sha256':digest(CYLINDER),'records':metadata,
                 'history':'20 observed frames for each origin; no revealed errors',
                 'geometry':'RealPDEBench controlled cylinder, same model frozen at Foil weights'})


@torch.no_grad()
def rollout(native,raw,out):
    rows=[]
    original=json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    known={r['file']:r['source']['downsampled_sha256']
           for r in json.loads(Path('reports/residual_research/statistics/full_test_coverage.json').read_text())}
    for case in original:
        with h5py.File(raw/case['file'],'r') as h:
            fields=np.stack([h[k][:,::2,::2] for k in ('u','v')])
        if hashlib.sha256(fields.tobytes()).hexdigest()!=known[case['file']]:
            raise ValueError('Changed rollout source')
        x=torch.from_numpy(np.stack([fields[:,s:s+20] for s in STARTS])).float().cuda()
        history={key:x for key in [('Native',0),*STATE['models']]}
        emitted={}
        for w in range(1,10):
            values=tuple(history.values())
            if w==1:
                native_by_policy=[predict_native(native,x)]*len(values)
            else:
                native_by_policy=torch.cat([native(x) for x in torch.cat(values).split(12)]).split(len(STARTS))
            for key,base in zip(history,native_by_policy):
                change=torch.zeros_like(base) if key[0]=='Native' else predict(STATE['models'][key],history[key],base)[0]
                forecast=base+change
                history[key]=forecast
                emitted[(key,w)]=(forecast,change,base)
        for (key,w),(forecast,change,base) in emitted.items():
            start_offset=20*w
            y=torch.from_numpy(np.stack([fields[:,s+start_offset:s+start_offset+20] for s in STARTS])).float().cuda()
            rows.extend(rows_for(y,forecast,change,case,STARTS,*key,w,base=base))
        print('rollout',case['file'],flush=True)
    compact(rows,out,'autonomous_180')
    publish_json(out/'autonomous_180_sources.json',{'window_count':9,'starts':STARTS,
                 'truth_inputs':'initial 20 frames only; all future truth read for scoring',
                 'historical_files':known})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','cache','raw','cylinder_cache','stats'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    gate=eligible(a.stats)
    active=sorted(k for k,v in gate.items() if v['eligible'])
    publish_json(a.stats/'transfer_gate.json',{'results':gate,'eligible':active,
                 'matched_new_blind':'No compatible new blind Foil track is available in the audited local inventory.'})
    if not active:
        print('No full-training candidate passed the transfer gate',flush=True)
        return
    methods={(k,s) for k in [*active,'B.rho.0','SimpleRes-cal'] for s in P['seeds']}
    initialize(a.run,a.cache,4,'cuda',methods=methods)
    native=Native()
    geometry(native,a.cylinder_cache,a.stats)
    rollout(native,a.raw,a.stats)


if __name__=='__main__':
    main()
