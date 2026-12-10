import hashlib
import json
import numpy as np
import pandas as pd
import torch
from experiment import ROOT,ROLES,folds
from state_data import HERE,CACHE,OUT,file_hash,dump

def main():
    prior=json.loads((OUT/'cache.json').read_text())
    direct=HERE/'weights/direct_long_42_best.pt'
    reference=json.loads((OUT/'release_checks.json').read_text())
    assert reference['direct_sha256']==file_hash(direct)
    for role in ROLES:
        assert file_hash(CACHE/(role+'.pt'))==prior['splits'][role]['cache']
    groups=folds(prior['splits']['fit']['rows'])
    usages=[]
    for folder in sorted((ROOT/'scores').iterdir()):
        kind,n,s=folder.name.split('_')
        n=int(n)
        files=sorted(set(r['file'] for r in prior['splits']['fit']['rows']))
        read=sorted(groups[n] if kind in ('cross','prefix','random') else groups[(n+1)%3]) if n>=0 else files
        state=sorted(set(files)-groups[n]) if n>=0 else files
        if kind in ('cross','prefix'):assert not set(read)&set(state)
        ft=pd.read_csv(folder/'frames.csv.gz')
        win=pd.read_csv(folder/'windows.csv.gz')
        ids=['arm','file','origin','split']
        assert (ft.groupby(ids).lead.nunique()==20).all()
        calc=ft[ft.lead>=2].groupby(ids).mse.mean()
        assert np.allclose(calc,win.set_index(ids).loc[calc.index].mse2_20,rtol=1e-6,atol=2e-11)
        baseline=(ft.mse+ft.alignment-ft.energy).groupby([ft.file,ft.origin,ft.lead])
        assert (baseline.max()-baseline.min()).max()<2e-9
        usages.append(dict(run=folder.name,state_train=[] if kind=='random' else state,state_normalization=state,head_train=read,number_of_frames=len(ft)))
    assert len(usages)==26
    full=pd.read_csv(ROOT/'whole/frames.csv.gz')
    assert len(full)==156*20*6*2
    assert len(pd.read_csv(ROOT/'cost.csv'))==10
    dump(ROOT/'receipt.json',dict(parent='6fd33c75f5ce25884dcd56cda006f89232936035',
        direct=file_hash(direct),fixed_input_stats=file_hash(HERE/'weights/normalization.pt'),
        sampler=reference['sampler_sha256'],cache={r:prior['splits'][r]['cache'] for r in ROLES},
        origins_manifest=file_hash(OUT/'cache.json'),frozen_source_files=files,
        prior_weights={p.name:file_hash(p) for p in (HERE/'weights').glob('*_best.pt') if p.name.startswith(('fir_','k1_','k4_'))},
        model_data_usage=usages,files={str(p.relative_to(ROOT)):file_hash(p) for p in sorted(ROOT.rglob('*'))
        if p.is_file() and p.suffix in ('.py','.csv','.gz','.png','.pt','.log','.json') and p.name!='receipt.json'}))
if __name__=='__main__':
    main()
