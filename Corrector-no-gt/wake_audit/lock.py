"""Freeze selected algorithms, source-trained parameters, prospective tests and archive identities."""
import argparse
import hashlib
import json
from pathlib import Path
from .engines import ROOT,SEEDS

NAMES=('engines.py','local.py','analogs.py','evaluate.py','piv.py','clock_factor.py','tank_clock.py','intervene.py',
       'REGISTRATION.md','results/catalog.json','results/selection.json','fit.py','small.py')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def assets():
    local=[ROOT/n for n in NAMES]+sorted((ROOT/'models').glob('*.pt'))
    old=ROOT.parent/'complement/weights'
    prior=[old/'analog_forced.pt',old/'pod_forced.pt']
    for s in SEEDS:prior.extend([old/f'fno_forced_{s}.pt',old/f'release_forced_{s}_open_ordered.pt'])
    return {str(p.relative_to(ROOT.parent)):digest(p) for p in local+prior}

def verify():
    path=ROOT/'results/model_lock.json'
    obj=json.loads(path.read_text())
    if digest(path)!=(ROOT/'results/model_lock.sha256').read_text().strip() or assets()!=obj['assets']:
        raise RuntimeError('scientific assets differ from the registered model lock')
    return obj

def create():
    path=ROOT/'results/model_lock.json'
    if path.exists():raise RuntimeError('use verify for an existing lock')
    import pandas as pd
    d=pd.read_csv(ROOT/'results/eval_forced_dev.csv.gz')
    t=d[(d.lo.isin([1,161]))&(d.hi==200)]
    risk=t.groupby(['arm','condition','file','lo']).mse.mean().groupby(level=[0,1,3]).mean().groupby(level=0).mean()
    cheap=['reference','mean','anchor','linear','dmd','harmonic','local_handoff']
    obj=dict(base='a52f412bf19a2463acd0a099732fd2a6612a1fdf',identity_registration='26d4f71b39ff072d06d1d887bc4eec2339ca8e6a',
             primary='1-200 native-relative positive and mean-relative negative; retain 161-200 and all per-case outcomes',
             source_selected_zero_neural_calls=risk[cheap].idxmin(),source_development_absolute_risk=risk.to_dict(),
             secondary='Swap only the early path. Independently cross donor matching and readout clock on a known facility with new conditions.',
             seeds=list(SEEDS),assets=assets())
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    (ROOT/'results/model_lock.sha256').write_text(digest(path)+'\n');verify()
    print(obj['source_selected_zero_neural_calls'],len(obj['assets']))
if __name__=='__main__':
    import sys
    create() if sys.argv[1]=='create' else verify()
