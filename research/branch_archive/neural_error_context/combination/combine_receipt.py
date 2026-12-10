"""Emit machine-readable identities, selected budgets, data sources and key field outcomes."""
import csv,json
import numpy as np
import pandas as pd
from combine_data import ROOT,TR,file_hash
from combine_score import PHASES
import torch

def record():
    arts={}
    for glob in ('*.json','*.pt','matched/*.json','multi/*.json'):
        for p in sorted(ROOT.glob(glob)):
            if p.name=='combination_receipt.json':continue
            arts[str(p.relative_to(ROOT))]=file_hash(p)
    fits=[]
    for g in ('combine_*[0-9]_curve.csv','matched/*_curve.csv','multi/*_curve.csv'):
        for p in sorted(ROOT.glob(g)):
            d=pd.read_csv(p);c=[v for v in d if v not in ('round','seconds')][0]
            ri=d.loc[d[c].idxmin()]
            fits.append(dict(run=str(p.relative_to(ROOT)),budget=int(d['round'].max()),selected=int(ri['round']),criterion=c,value=float(ri[c]),training_seconds=float(d.seconds.max()),error=None))
    for glob in ['dense_*.pt','weighted12_*.pt','exact12_*.pt']:
        for p in sorted(ROOT.glob(glob)):
            ck=torch.load(p,map_location='cpu');state=ck['weights']
            d=pd.read_csv(p.with_suffix('.csv'));count=sum(v.numel() for v in state.values())
            fits.append(dict(run=p.name,budget=ck['budget'],selected=ck['step'],trainable_parameters=int(count),criterion=ck['criterion'],source=ck.get('validation',ck.get('values')),training_seconds=float(d.seconds.max()),error=None))
    sources={role:file_hash(TR/f'{role}_cache.json') for role in PHASES if role!='source_selection'}
    for role in ['sim_fit','sim_validation']:
        p=ROOT.parent/f'{role}_cache.json'
        if p.exists():sources[role]=file_hash(p)
    for role in ('sim_fit','sim_validation'):
        path=ROOT.parent/f'{role}_lineage.json'
        if path.is_file():sources[role+'_lineage']=file_hash(path)
    score=pd.read_csv(ROOT/'combo_source_selection_unique.csv').set_index('arm')
    orig={k:float(score.loc[k,'mse']) for k in ['native','strong','H','empirical','BIV','stack11','fforma11','synapse11','oracle11_window']}
    report=dict(original_source=orig,existing_five_phases='development_only',new_target_fields_read=False,artifacts=arts,fits=fits,cache_manifests=sources)
    (ROOT/'combination_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':record()
