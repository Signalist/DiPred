"""Seal source paths, model bytes, record identifiers and planned comparisons before scoring test flow."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from complement.data import records
from .data import ROOT
from .compare_paths import Forecast

FORCED=['modal_ordered_oof','modal_unordered_oof','modal_no_pulse_oof','modal_prior_oof','modal_open_oof',
        'modal_flip_start_oof','modal_equal_plus_oof','modal_equal_minus_oof','modal_energy_oof',
        'boundary_isotropic_oof','boundary_isotropic_unordered_oof','cond_independent','native','strong','open',
        'reference','anchor','linear','mean','small_handoff','local_handoff']
AIRFOIL=['modal_ordered','modal_unordered','modal_no_pulse','modal_prior','modal_open','modal_flip_start',
         'modal_equal_plus','modal_equal_minus','modal_energy','native','flat','strong','mean','cond_independent']


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def package(d):
    path=ROOT/'results'/('freeze_'+d+'.json')
    if path.exists():raise FileExistsError(path)
    home=ROOT.parent;weights=ROOT/'weights';files=set()
    # Include actual implementation files and the historical operators that execute in the forecast.
    files.update(ROOT.glob('*.py'))
    for name in ['flow.py','analog.py','correct.py','neural.py','wake_audit/analogs.py','wake_audit/engines.py',
                 'wake_audit/local.py','wake_audit/evaluate.py','long_piv/vendor/fourier2d.py','complement/data.py',
                 'residual_evolution/core.py','residual_evolution/position.py','spatial_subspace/common.py']:
        files.add(home/name)
    fs=[42,7,109] if d=='forced' else [42]
    groups={}
    if d=='forced':
        for role in ('fit','dev','test'):
            groups[role]=[dict(file=r['file'],re=r['re']) for r in records('forced_'+role)]
        files.update(home/'complement/weights'/n for n in ['pod_forced.pt','analog_forced.pt'])
        for bs in (42,7,109):
            files.update((home/'complement/weights'/f'fno_forced_{bs}.pt',home/'complement/weights'/f'release_forced_{bs}_open_ordered.pt',
                          home/'wake_audit/models'/f'small_forced_{bs}.pt'))
        files.update((home/'wake_audit/models/linear.pt',home/'wake_audit/results/selection.json',home/'complement/results/ledger.json'))
        for s in fs:
            for m in ('isotropic','isotropic_unordered'):
                files.add(weights/f'boundary_path_forced_{m}_oof_{s}_b42.pt')
    else:
        from flow import PROTOCOL,CHECKPOINT
        ledger=json.loads(PROTOCOL.read_text())['records']
        for role,tag in [('fit','train'),('dev','development'),('test','test')]:
            groups[role]=[dict(file=r['file'],re=r['re']) for r in ledger[tag]]
        files.update((home/'models/analogsplit_s20_seed42_r1.pt',home/'models/analogdiagonal_s20_seed42_r1.pt',
                      home/'models/flow_templates.pt',home/'spatial_subspace/weights/A_42.pt'))
    for s in fs:
        for mode in ('ordered','unordered','prior','open','no_pulse'):
            tag=mode+('_oof' if d=='forced' else '')
            p=weights/f'modal_{d}_{tag}_{s}_b42.pt'
            if torch.load(p,map_location='cpu')['epoch']!=2:raise ValueError(p)
            files.add(p)
        for kind in ('ordered','unordered'):files.add(weights/f'initial_{d}_{kind}_{s}_b42.pt')
    files.update((weights/f'gain_bank_{d}.pt',weights/f'physical_means_{d}.pt'))
    for mode in ('ordered','unordered','no_preview'):
        files.add(weights/f'path_bank_{d}_{mode}_b42.pt')
    for a,b in [('fit','dev'),('fit','test'),('dev','test')]:
        assert not ({r['file'] for r in groups[a]}&{r['file'] for r in groups[b]})
        assert not ({r['re'] for r in groups[a]}&{r['re'] for r in groups[b]})
    receipt=dict(domain=d,primary='modal_ordered'+('_oof' if d=='forced' else ''),arms=FORCED if d=='forced' else AIRFOIL,
                 roles=groups,history='These public source-disjoint test records have been used in earlier work, including related local projects. No current-candidate test trajectories were opened for selection.',
                 primary_spans=[[1,200],[161,200]],secondary_spans=[[1,20],[1,400],[361,400],[1,800],[761,800]],
                 horizon=1200 if d=='forced' else 840,grid_stride=420,
                 forecast='Only the first twenty observations. No real state thereafter. Each feedback arm reissues the actual frozen predictor on its own previous twenty outputs.',
                 score='From one full-horizon release score all spans. Average origins within files, files within Re and weight Re equally. Show paired condition effects and wins. Repeated training samples are not new physical conditions.',
                 training_seeds=fs,primary_backbone=42,additional_backbone_transfer=[7,109] if d=='forced' else [],
                 additional_runs='Training seeds 7/109 on primary and order-erased comparator with fixed backbone. Backbone transfer retains the seed-42 corrector and swaps only the native FNO, compared with matching native, handoff and open.',
                 sha256={str(p.relative_to(home)):digest(p) for p in sorted(files)})
    if d=='dipred':receipt['packaged_checkpoint_sha256']=digest(CHECKPOINT)
    path.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    return path


def verify(d):
    q=ROOT/'results'/('freeze_'+d+'.json')
    receipt=json.loads(q.read_text())
    for name,value in receipt['sha256'].items():
        assert digest(ROOT.parent/name)==value,name
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('seal','verify'));p.add_argument('domain')
    a=p.parse_args()
    if a.task=='seal':print(package(a.domain))
    else:print('verified',len(verify(a.domain)['sha256']),'files')
