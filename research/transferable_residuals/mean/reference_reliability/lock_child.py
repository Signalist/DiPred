"""Freeze supplementary source-trained families without consulting their open-domain scores."""
import argparse
import hashlib
import json
import math
import pandas as pd
from risk_net import HERE,torch
def weight(tag,seed):
    path=HERE/f'{tag}_{seed}.pt'
    ck=torch.load(path,map_location='cpu')
    expected=1800
    assert pd.read_csv(HERE/f'{tag}_{seed}_curve.csv').step.max()==expected
    return dict(filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),step=ck['step'],metrics=ck['scores'])
def main(family):
    d=json.loads((HERE/'freeze.json').read_text());families=['risk_42','free_42','population_42','history_42']
    d['models']={key:d['models'][key] for key in families}
    if family=='trend':
        t=json.loads((HERE/'trend_freeze.json').read_text());chosen=t['candidate']
        d['models'].update(t['models'])
        if t['advance']:
            for seed in (43,44):d['models'][f'{chosen}_{seed}']=weight(chosen,seed)
        d['source_selected']=chosen
        d['models']['hist_clean_42']=weight('hist_clean',42)
    else:
        for arm in ['anchor_local','anchor_patch','hist_clean']:
            d['models'][arm+'_42']=weight(arm,42)
        def score(key):
            n,s,j,l=d['models'][key+'_42']['metrics']
            return .4*math.log(n)+.2*(math.log(s)+math.log(j)+math.log(l))
        d['source_selected']=min(['anchor_local','anchor_patch'],key=score)
    file=HERE/f'{family}_issuance.json'
    if file.exists() and json.loads(file.read_text())!=d:raise ValueError('Changed source issuance')
    file.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family',choices=['trend','anchor']);main(p.parse_args().family)
