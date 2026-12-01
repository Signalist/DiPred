"""Pin source-selected models, target identities and release assets before access to target velocities."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from flow import CHECKPOINT,PROTOCOL
from conditional_rollout.data import digest,OUT as OLD_OUT
from conditional_rollout.seal import verify as prior_verify
from .data import ROOT,OUT,WEIGHTS,SEEDS,BASE,records,save
from .trial import ARMS,TRANSFER
STUDY=ROOT.parent
COHORTS={'station_middle':('station','known physical records, disjoint time segment'),
         'paired_sim':('station','new numerical trajectories, same 26 historical Re'),
         'forced_test':('forced','30 new experimental trajectories at four source-held-out Re'),
         'forced_transfer':('station','same forced files and starts, original stationary backbone and reference')}
SELECTABLE=('reference','native','widehard','widesmooth','smooth','smoothopen','legacy','oldopen','open','pod_compact_observed',
            'pod_compact_unordered','pod_compact_ordered','opod_compact_ordered')
def hashes():
    local=[ROOT/p for p in ('data.py','references.py','oscillator.py','forks.py','residual.py','onpolicy.py','wide.py','controls.py','policy.py','preview.py',
                             'release_value.py','rollout.py','trial.py','deploy.py','diagnosis.py','audit_source.py','seal.py','PROTOCOL.md')]
    local+=list(WEIGHTS.glob('*'))+[OUT/'ledger.json',OLD_OUT/'freeze.json',OLD_OUT/'freeze.sha256']
    for domain in ('station','forced'):
        for data in ('fit','dev'):local.append(OUT/f'data_{domain}_{data}.json')
    a={str(p.relative_to(STUDY)):digest(p) for p in sorted(local) if p.is_file()}
    a.update(checkpoint=digest(CHECKPOINT),naca_protocol=digest(PROTOCOL))
    return a

def source_rank(domain):
    bins=[]
    for seed in SEEDS:
        tags=('station_dev','preview_dev','compact_dev','wide_dev') if domain=='station' else ('forced_dev',)
        for name in tags:
            with np.load(OUT/f'trial_{name}_{domain}_{seed}.npz') as a:
                for i,k in enumerate(a['arm']):
                    if k not in SELECTABLE:continue
                    z=a['values'][:,i,:,0]
                    for re,e in zip(a['re'],np.column_stack((z[:,:10].mean(1),z[:,8:10].mean(1)))):
                        bins.append((k,seed,re,*e))
    scores=pd.DataFrame(bins,columns=['arm','seed','re','early','tail']).groupby(['arm','seed','re']).mean()
    risk=scores.groupby(level=0).mean()
    if set(risk.index)!=set(SELECTABLE):raise ValueError(set(SELECTABLE)-set(risk.index))
    # The controlled-domain historical open fit was learned on stationary R; retain as transfer control only.
    choices=risk.drop(index='oldopen') if domain=='forced' else risk
    best=choices.mean(1).min()
    preference=('reference','native','smooth','widehard','widesmooth','smoothopen','pod_compact_observed','pod_compact_unordered','pod_compact_ordered',
                'opod_compact_ordered','open','legacy','oldopen')
    eligible=set(choices.index[choices.mean(1)<=best*1.005])
    selected=next(k for k in preference if k in eligible)
    return selected,risk.to_dict(orient='index')

def create():
    if (OUT/'freeze.json').exists():raise RuntimeError('use verify to check the existing registration')
    prior_verify()
    for name in ('station','forced'):
        for s in SEEDS:
            for tmpl in ('preview_{d}_{s}.npz','preview_{d}_open_{s}.npz','release_value_{d}_{s}.json',
                         'release_{d}_{s}_closed_ordered.pt','fork_{d}_{s}.json','residual_{d}_{s}.json'):
                assert (WEIGHTS/tmpl.format(d=name,s=s)).is_file()
        assert (WEIGHTS/f'reliability_{name}.json').is_file()
        assert (OUT/f'deployment_audit_{name}.json').is_file()
        for seed in SEEDS:assert (WEIGHTS/f'onpolicy_{name}_{seed}.json').is_file()
    for kind in ('airfoil','dipred'):
        for s in (SEEDS if kind=='airfoil' else [42]):
            for pat in ('fork_{}_{}.json','onpolicy_{}_{}.json','preview_{}_{}.npz','preview_{}_open_{}.npz'):assert (WEIGHTS/pat.format(kind,s)).is_file()
    selections={k:source_rank(k) for k in ('station','forced')}
    cfg=dict(parent=BASE,cohorts={k:dict(reference=d,role=role,records=records(k),starts=[1380] if k=='station_middle' else [0,2770])
                                for k,(d,role) in COHORTS.items()},
             source_selection=selections,primary_candidate='pod_compact_ordered',primary_control='smooth',
             other_critical=['pod_compact_unordered','pod_compact_observed','opod_compact_ordered','reference','native'],
             primary=['1-200','161-200'],secondary=['1-20','21-80','81-160','361-400','761-800','1161-1200','1-400','1-800','1-1200'],
             inference='Use Re means of per-file means of seed/start means; paired bootstrap 8000 replicates; two-sided 97.5% marginal intervals on the two primary periods. With four forced Re show all four effects and exact sign-test resolution. Other pairs, slices and model-selection outcomes are descriptive.',
             backbone='station and forced three-seed FNO; zero-adaptation and original NACA source refit separately on stationary_middle/paired_sim; airfoil has three frozen FNO and DiPred a single checkpoint (42).',
             arms=ARMS,transfer_arms=TRANSFER,source_rule='Equal weight to both absolute primary MSEs then simplest within 0.5% of the minimum source risk.',
             target_fitting=False,assets=hashes())
    save(OUT/'freeze.json',cfg);(OUT/'freeze.sha256').write_text(digest(OUT/'freeze.json')+'\n')
    print('registered',[(k,v[0]) for k,v in selections.items()],len(cfg['assets']),flush=True)
def verify():
    path=OUT/'freeze.json';cfg=json.loads(path.read_text())
    if digest(path)!=(OUT/'freeze.sha256').read_text().strip() or cfg['assets']!=hashes():
        raise RuntimeError('registered assets or manifest differ from their frozen version')
    return cfg
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('task',choices=['create','verify']);args=a.parse_args()
    (create if args.task=='create' else verify)()
