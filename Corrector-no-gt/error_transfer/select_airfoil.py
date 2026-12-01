"""Compare the global and regional calibration on development before training confirmation controls."""
import argparse
import json

import pandas as pd
from .data import ROOT
from .posterior_rollout import fit, checkpoint, score
from wake_audit.evaluate import configure

DECISION = ROOT/'results/airfoil_development_choice.json'


def span(file, lo, hi):
    frame = pd.read_csv(file, usecols=['file','condition','t','mse'])
    a = frame[(frame.t>=lo-1) & (frame.t<hi)]
    return a.groupby(['condition','file']).mse.mean().groupby(level='condition').mean().mean()


def select():
    rows = {}
    for arm in ('wave_coherent_fixed', 'wave_region_coherent_fixed'):
        rows[arm]={}
        for op in ('dipred','foil_fno'):
            f = ROOT/'results/matched'/f'{op}_dev_400_original_b42_c42_s42_posterior_{arm}.csv.gz'
            rows[arm][op] = {k:float(span(f,lo,hi)) for k,lo,hi in [('mean',1,200),('tail',161,200)]}
        f = ROOT/'results/matched'/f'dipred_dev_840_grid_b42_c42_s42_posterior_{arm}.csv.gz'
        rows[arm]['extended'] = float(span(f,1,840))
    small, large = rows.values()
    # Additional spatial coefficients must benefit both primary time intervals, retain transfer,
    # and materially improve average error before accepting the larger calibration.
    regional = (large['dipred']['mean'] < .995*small['dipred']['mean']
                and large['dipred']['tail'] <= small['dipred']['tail']
                and large['foil_fno']['mean'] <= small['foil_fno']['mean']
                and large['extended'] <= small['extended'])
    primary = list(rows)[int(regional)]
    decision = dict(primary=primary, data=rows, rule='Prefer 16 scalar gains. Choose 192 spatial coefficients if the DiPred 200-frame mean improves by at least 0.5%, the DiPred terminal and 840-frame mean do not degrade, and the transferred NACA FNO 200-frame mean does not degrade.')
    if DECISION.exists() and json.loads(DECISION.read_text()) != decision:
        raise ValueError('development choice already registered with other data')
    DECISION.write_text(json.dumps(decision,indent=2)+'\n')
    return decision


def calibration(primary):
    import torch
    def ready(name, s):
        p=checkpoint(name,s)
        return p.is_file() and torch.load(p,map_location='cpu')['epoch']==2
    plain=primary[len('wave_'):]
    missing=[x for x in [plain, plain.replace('_fixed','_amplitude')] if not ready(x,42)]
    if missing:
        fit(missing,42)
    controls=['open__'+primary,'static__'+primary]
    if not all(ready(c,42) for c in controls):
        fit(controls,42)
    probes=controls+[a+'__'+primary for a in ['minus','energy','drop','reverse','prior','prior_after_first']]
    score(probes,42,'dev',400,'original','dipred',42)
    for seed in [7,109]:
        arms=[primary,primary+'_exchangeable']
        if not all(ready(m,seed) for m in arms):
            fit(arms,seed)
        score(arms,seed,'dev',400,'original','dipred',42)
    print('Selected-model calibration complete',primary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['select','calibrate'])
    a=p.parse_args()
    configure('cuda')
    choice=select()
    print(json.dumps(choice,indent=2),flush=True)
    if a.action=='calibrate':
        calibration(choice['primary'])
