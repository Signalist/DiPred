import argparse
import json
import math
import subprocess
import sys
import pandas as pd
from risk_net import HERE,torch
from freeze_rel import sha
def entry(arm,seed):
    path=HERE/f'{arm}_{seed}.pt';ck=torch.load(path,map_location='cpu')
    a,b,c=ck['scores'];score=.5*math.log(a)+.25*math.log(b)+.25*math.log(c)
    return dict(filename=path.name,sha256=sha(path),arm=arm,seed=seed,step=ck['step'],metrics=ck['scores'],source_score=score)
def main(advance):
    baseline=json.loads((HERE/'freeze.json').read_text());first=baseline['source_selected']
    base=baseline['models'][first+'_42']['source_score']
    cand={arm:entry(arm,42) for arm in ['trend','trend_free','trend_plain']}
    for arm in cand:
        curve=pd.read_csv(HERE/f'{arm}_42_curve.csv')
        if curve.step.max()!=1800:raise ValueError('Missing final source step: '+arm)
    chosen=min(['trend','trend_free'],key=lambda a:cand[a]['source_score'])
    go=cand[chosen]['source_score']<base-.01 and cand[chosen]['metrics'][0]<=1.015
    target=HERE/'trend_freeze.json';contents=dict(advance=go,candidate=chosen,source_step=1800,first_family=first,
          first_composite=base,models={k+'_42':v for k,v in cand.items()},frozen_before_seed_replication=True)
    if target.exists() and json.loads(target.read_text())!=contents:raise ValueError('freeze changed')
    target.write_text(json.dumps(contents,indent=2)+'\n')
    print('source gate',chosen,go,cand[chosen],flush=True)
    if advance and go:
        subprocess.run([sys.executable,str(HERE/'train_rel.py'),'--arms',chosen,'--seeds','43','44','--steps','1800'],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--advance',action='store_true');main(p.parse_args().advance)
