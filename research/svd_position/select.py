"""Freeze the boundary scan and matched full-study arms from selection scores."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from research.residual_20to20.data import digest
from .losses import ARMS, PROTOCOL as P
from .train import publish_json


def load_table(root, stage):
    result = []
    for path in sorted((root/'receipts').glob(f'{stage}.*.json')):
        row = json.loads(path.read_text())
        trace = root/'traces'/f'{row["id"]}.csv.gz'
        if digest(trace) != row['trace_sha256']:
            raise ValueError(f'Changed screening log: {trace}')
        result.append(row)
    return result


def metric(row):
    return float(row['validation_mse'])


def candidates(rows, arm):
    return [r for r in rows if r['arm']==arm and r['mode']=='rho' and r['status']=='ok']


def ordered(rows):
    return sorted(rows, key=lambda row:(metric(row),row['rho'],row['arm']))


def screen(root):
    rows = load_table(root, 'screen')
    n = 1 + len(ARMS)*(len(P['rho'])-1 + len(P['fixed_lambda']))
    if len(rows) != n:
        raise ValueError(f'Screen incomplete ({len(rows)} / {n})')
    base, = candidates(rows,'B')
    return rows, base


def extension(root):
    rows, base = screen(root)
    extend = []
    for arm in ARMS:
        choices = ordered(candidates(rows,arm))
        if choices and metric(choices[0]) < metric(base):
            r = choices[0]['rho']
            if r == .01:
                extend.append((arm,.003,'rho'))
            if r == 1:
                extend.append((arm,3.,'rho'))
    publish_json(root/'extension.json', {'run_sha256':digest(root/'run.json'), 'arms':extend,
                                       'criterion':'Extend a validation winner at a boundary when it beats B.'})
    print('boundary', extend, flush=True)


def full(root):
    rows, base = screen(root)
    extended = load_table(root,'extended')
    boundary = json.loads((root/'extension.json').read_text())
    if len(extended) != len(boundary['arms']):
        raise ValueError('Extended screen incomplete')
    rows.extend(extended)
    selected = [('B',0.,'rho')]
    decisions = []
    for position in range(1,6):
        fits = ordered([row for arm in ARMS if ARMS[arm][0]==position for row in candidates(rows,arm)])
        if not fits:
            decisions.append({'position':position,'reason':'no completed calibrated arm'})
            continue
        best = fits[0]
        selected.append((best['arm'],best['rho'],'rho'))
        decisions.append({'position':position,'validation_winner':best['id'],'win_pct':100*(1-metric(best)/metric(base))})
    needed = [('P2-sub','same-position ordinary smoothness comparator')]
    needed.extend((arm,'shared subspace loss at different taps') for arm in ('P1-sub','P3-sub'))
    for arm, reason in needed:
        best = ordered(candidates(rows,arm))[0]
        selected.append((arm,best['rho'],'rho'))
        decisions.append({'arm':arm,'screen':best['id'],'reason':reason})
        if arm=='P2-sub':
            selected.append(('P2-time',best['rho'],'rho'))
    ref = np.asarray(base['validation']['mse']).reshape(5,2,2,20).mean((1,2,3))
    for arm in ARMS:
        best_case = ordered(candidates(rows,arm))
        if not best_case:
            continue
        best = best_case[0]
        test = np.asarray(best['validation']['mse']).reshape(5,2,2,20).mean((1,2,3))
        gain = 100*(1-test.mean()/ref.mean())
        if gain >= .10 and (test<ref).sum() >= 4:
            selected.append((arm,best['rho'],'rho'))
            decisions.append({'arm':arm,'screen':best['id'],'validation_gain_pct':float(gain),
                              'better_validation_tracks':int((test<ref).sum())})
    conflicts = []
    for row in rows:
        if row['arm'] == 'B' or row['mode']!='rho' or row['status']!='ok':
            continue
        cal = root/'calibration'/f'{row["seed"]}.{row["arm"]}.json'
        calibration = [v['cosine'] for v in json.loads(cal.read_text())['records']]
        with gzip.open(root/'traces'/f'{row["id"]}.csv.gz','rt') as handle:
            end = [float(r['cosine']) for r in csv.DictReader(handle)][-20:]
        if sum(x<0 for x in calibration)>=6 and float(np.median(end))<0:
            conflicts.append((float(np.median(end)),metric(row),row))
    conflict = None
    if conflicts:
        _,_,winner = min(conflicts,key=lambda v:(v[0],v[1],v[2]['id']))
        selected.extend((winner['arm'],winner['rho'],kind) for kind in ('rho','projected'))
        conflict = winner['id']
    # A high-weight comparison documents a controlled failure through a full budget.
    failures = [row for row in rows if row['mode']=='rho' and row['arm']!='B' and row['status']=='ok' and row['rho']==1]
    worst = max(failures,key=metric,default=None)
    if worst and metric(worst)>metric(base):
        selected.append((worst['arm'],worst['rho'],'rho'))
    selected = list(dict.fromkeys(selected))
    publish_json(root/'selected.json', {'run_sha256':digest(root/'run.json'), 'arms':selected,
                                      'selection_only':True,'selection_rows':len(rows),
                                      'decisions':decisions,'projection_candidate':conflict,
                                      'full_negative_control':None if worst is None else worst['id']})
    print('full',selected,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('extend','full'))
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    (extension if args.stage=='extend' else full)(args.output)


if __name__ == '__main__':
    main()
