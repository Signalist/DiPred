"""Verify the release against the per-window, per-lead and optimizer records."""
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import torch

from state_data import HERE,OUT,dump,file_hash
from flow import ROOT as CORRECTOR, SOURCE

def main():
    cache=json.loads((OUT/'cache.json').read_text())
    live=json.loads((OUT/'checks.json').read_text())
    assert live['backbone']==cache['files']['current.pt']
    tracked=json.loads((OUT/'parent_sources.json').read_text())
    assert not tracked['unmatched']
    parent=json.loads((HERE/'protocol.json').read_text())['parent_corr']
    for name,expected in tracked['source_sha256'].items():
        live_path=(CORRECTOR/name[len('Corrector-no-gt/'):]) if name.startswith('Corrector-no-gt/') else (SOURCE/name)
        original=subprocess.check_output(['git','show',parent+':'+name],cwd=HERE)
        assert hashlib.sha256(original).hexdigest()==expected==file_hash(live_path)
    sampler=dict(stages=cache['sampler'],sign=cache['sign'],normalization=cache['normalization'],
                 backbone=live['backbone'],protocol=live['protocol'],
                 network=tracked['source_sha256']['reliability/networks.py'])
    sam_hash=hashlib.sha256(json.dumps(sampler,sort_keys=True).encode()).hexdigest()
    raw=pd.read_csv(OUT/'lead_raw.csv.gz')
    win=pd.read_csv(OUT/'windows.csv.gz')
    keys=['split','file','origin','arm','seed']
    a=raw.groupby(keys).mse.mean().sort_index()
    b=win.set_index(keys).mse.sort_index()
    assert a.index.equals(b.index)
    assert np.allclose(a,b,rtol=4.e-6,atol=1.e-12)
    direct=win.query("arm=='direct'")[['split','file','origin','mse']].rename(columns={'mse':'base'})
    joined=win.merge(direct,on=['split','file','origin'],validate='many_to_one')
    credit=joined[['mean_credit','amplitude_credit','shape_credit']].sum(axis=1)
    assert np.allclose(joined.base-joined.mse,credit,rtol=.003,atol=2.e-10)
    assert np.allclose(joined.mean_field+joined.within,joined.mse,rtol=1.e-6)
    runs=[]
    for folder in [HERE,HERE/'budget_extension']:
        for v in sorted((folder/'results').glob('val_*.json')):
            label=v.stem[4:]
            if label.startswith('tiny_'): continue
            entries=json.loads(v.read_text())
            checkpoint=folder/'weights'/(label+'_best.pt')
            m=torch.load(checkpoint,map_location='cpu')
            log=pd.read_csv(folder/'results'/('train_'+label+'.csv'))
            assert len(log)==entries[-1]['step'] and log.step.tolist()==list(range(1,len(log)+1))
            assert int(m['step'])==min(entries,key=lambda z:z['mse'])['step']
            assert np.isfinite(log.select_dtypes(include=np.number)).all().all()
            rng=np.random.default_rng(m['seed'])
            files=[r['file'] for r in cache['splits']['fit']['rows']]
            p=np.array([1/files.count(s) for s in files])
            p/=p.sum()
            order=rng.choice(len(files),(len(log),12),p=p)
            runs.append(dict(folder=folder.name,model=m['arm'],seed=m['seed'],max_steps=len(log),
                selected_step=m['step'],selected_sha256=file_hash(checkpoint),exposures=12*len(log),
                unique_windows=len(np.unique(order)),ordered_minibatches_sha256=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest()))
    pd.DataFrame(runs).to_csv(OUT/'training_receipts.csv',index=False)
    dump(OUT/'release_checks.json',dict(sampler=sampler,sampler_sha256=sam_hash,
        source_splits={k:v['split'] for k,v in cache['splits'].items()},direct_sha256=file_hash(HERE/'weights/direct_long_42_best.pt'),
        raw_score_rows=len(raw),window_score_rows=len(win),max_disagreement=float(np.max(np.abs(a-b))),
        max_credit_disagreement=float(np.max(np.abs(joined.base-joined.mse-credit))),parent_source_files=len(tracked['source_sha256']),
        artifacts={str(p.relative_to(HERE)):file_hash(p) for p in sorted(HERE.rglob('*'))
                   if p.is_file() and p.name not in ('release_checks.json','RESULTS.md','README.md')
                   and p.suffix in ('.py','.pt','.csv','.gz','.png','.json','.log','.md')}))

if __name__=='__main__':
    main()

