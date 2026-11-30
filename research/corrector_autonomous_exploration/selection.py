"""Select on the original development trajectories, train isolated copies, then seal."""
import argparse
from time import perf_counter

import torch
from research.corrector_residual_feedback.model import predict
from research.corrector_cross_window_spacetime.weights import load_archived
from research.corrector_spacetime_validation.outer import subset
from . import modes, spectral
from .common import (CACHE, OUT, LAST, ROOT, PRIOR, atomic_json, certify, development, groups,
                     read_json, register, save_csv, sha, study)
from .training import design, metrics


def family(arm):
    return modes if arm in modes.METHODS else spectral


def get_output(arm,rec,subj,data,scale,matrix=None,h=None):
    assert sha(ROOT/rec['path'])==rec['sha256']
    if arm in (*modes.METHODS,*spectral.METHODS):
        weights=torch.load(ROOT/rec['path'],map_location=data.p.device,weights_only=True)
        return family(arm).forecast(data,arm,weights,h)
    net=load_archived(rec,data.p.device)
    return predict(net,design(data,subj,scale,matrix,arm,h),scale)


def choose_linear():
    rows=[read_json(OUT/f'{family}_screening.json')['rows'][0] for family in ('spectral','modes')]
    return min(rows,key=lambda r:r['mse'])['arm']


def analytic():
    assert not (OUT/'FROZEN.json').exists()
    begin=perf_counter()
    register()
    arm=choose_linear()
    subj=study()
    train=subj.get('train')[0]
    old,dev=development(subj)
    method=family(arm)
    records=method.fit_scope(train,'main',method.METHODS)
    rows=[]
    for name,rec in records.items():
        output=get_output(name,rec,subj,dev,subj.scale)
        summary,tracks=metrics(dev,output)
        rows.append(dict(arm=name,**summary,tracks=tracks,core=(name==arm)))
    atomic_json(OUT/'development_analytic.json',dict(arm=arm,rows=rows,seconds=perf_counter()-begin))
    print('CONFIRM',[(r['arm'],r['mse']) for r in rows],flush=True)


def choose():
    assert not (OUT/'FROZEN.json').exists()
    candidate='DelayTransfer'
    subj=study()
    old,dev=development(subj)
    record=read_json(CACHE/'fit_log.json')[candidate]['rows'][-1]
    assert record['step']==6000
    matrix=torch.tensor(read_json(OUT/'transfer.json')['matrix'],device=dev.x.device,dtype=torch.double)
    analytic=read_json(OUT/'development_analytic.json')
    summary,tracks=metrics(dev,get_output(candidate,record,subj,dev,subj.scale,matrix))
    comparison=[dict(arm=candidate,**summary,tracks=tracks,core=True),*analytic['rows']]
    chosen=min((r for r in comparison if r['core']),key=lambda r:r['mse'])
    # Read only the signed development comparator before the freeze.
    import csv
    with (LAST/'scores.csv').open() as f:
        reference=next(float(r['mse']) for r in csv.DictReader(f)
                       if r['split']=='development_extended' and r['arm']=='A-simple')
    methods=[candidate,analytic['arm']]
    pressure=100*(1-chosen['mse']/reference)>1.
    decision=dict(winner=chosen['arm'],formal=methods,rows=comparison,simple_dev=reference,
                  pressure_eligible=pressure,rule='minimum complete 492-window physical trajectory-equal MSE')
    atomic_json(OUT/'selections.json',decision)
    print('CHOSEN',chosen['arm'],chosen['mse'],pressure,flush=True)


def pressure(scope):
    assert not (OUT/'FROZEN.json').exists()
    choice=read_json(OUT/'selections.json')
    assert choice['pressure_eligible']
    arm=choice['winner']
    if arm=='DelayTransfer':
        from .training import run
        run([arm],6000,scope)
    else:
        s=study()
        train=s.get('train')[0]
        plan=read_json(ROOT/'results/corrector_spacetime_validation/outer_split_manifest.json')[scope]
        active=subset(train,plan['active'])
        assert not set(groups(active.cases))&set(plan['held_files']) and all(c['re']!=plan['re'] for c in active.cases)
        family(arm).fit_scope(active,scope,[arm])


def freeze(pressure_scopes):
    assert not (OUT/'FROZEN.json').exists()
    plan=register()
    from .registry import build
    build()
    chosen=read_json(OUT/'selections.json')
    receipts=read_json(CACHE/'fit_log.json')
    analytic=choose_linear()
    kind='modes' if family(analytic)==modes else 'spectral'
    records=read_json(OUT/f'{kind}_main.json')['models'].copy()
    for name in ('DelayTransfer','Delay'):
        records[name]=receipts[name]['rows'][-1]
        assert records[name]['step']==6000
    copies={}
    for scope in pressure_scopes:
        if chosen['winner']=='DelayTransfer':
            copies[scope]=receipts[scope+'_DelayTransfer']['rows'][-1]
            assert copies[scope]['step']==6000
        else:
            copies[scope]=read_json(OUT/f'{kind}_{scope}.json')['models'][chosen['winner']]
    saved={r['path']:r['sha256'] for r in [*records.values(),*copies.values()]}
    assert all(sha(ROOT/p)==d for p,d in saved.items())
    rows=[dict(arm=name,updates=fit['updates'],training_seconds=fit['rows'][-1]['elapsed'],
               cache_restore_seconds=fit['data_restore_seconds'],scale=fit['scale'],schedule_sha256=fit['schedule_sha256'])
          for name,fit in receipts.items()]
    aux=read_json(OUT/'auxiliary.json')['rows']
    assert len(aux)==4
    rows.extend(dict(arm=r['arm'],updates=r['updates'],training_seconds=r['elapsed'],inherited_step=1000) for r in aux)
    save_csv('fit_budget.csv',rows)
    assert sum(r['updates'] for r in rows)<=24000
    train_rows=[{k:v for k,v in r.items() if k!='tracks'} for f in receipts.values() for r in f['rows']]
    train_rows.extend({k:v for k,v in r.items() if k!='tracks'} for r in aux)
    save_csv('training.csv',train_rows)
    prev=certify(LAST)[0]
    sources={str((ROOT/'research'/OUT.name/name).relative_to(ROOT)):sha(ROOT/'research'/OUT.name/name) for name in
             ('common.py','training.py','features.py','spectral.py','modes.py','probe.py','selection.py','structure.py','evaluation.py','auxiliary.py','patch_probe.py','registry.py')}
    names=['protocol.json','PROTOCOL.md','development_expansion.json','later_plan.json','period_plan.json',
           'triplet_manifest.json','native_development.json','native_train.json','selections.json','transfer.json',
           'training.csv','fit_budget.csv','spectral_screening.json','modes_screening.json','development_analytic.json',
           f'{kind}_main.json','auxiliary.json','aux_calibration.json','patch_screening.json','training_states/Delay_1000.pt','screening_results.csv','idea_registry.json','exploration_log.md']
    for scope in pressure_scopes:
        names.append(f'transfer_{scope}.json' if chosen['winner']=='DelayTransfer' else f'{kind}_{scope}.json')
    frozen=dict(bindings={n:sha(OUT/n) for n in names},source=sources,checkpoints=saved,models=records,
                outer=copies,formal=chosen['formal'],winner=chosen['winner'],prior_test_manifest_blob=plan['prior_test_manifest_blob'],
                controls=['Native','Simple-2000','A-simple','S3','B','R-local_MSE','R-endpoint_MSE','R-endpoint_J4','IB_EN'],
                comparison_archive=sha(LAST/'artifact_audit.json'),external_boundary=sha(PRIOR/'artifact_audit.json'),
                history_interventions=['correct','zero','reverse','mask_last2','same_Re_other_track'],
                inference_strength=1,denoising=[99,66,33,0],seed=42)
    atomic_json(OUT/'FROZEN.json',frozen)
    print('FROZEN',sha(OUT/'FROZEN.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('analytic','choose','pressure','freeze'))
    p.add_argument('scopes',nargs='*')
    a=p.parse_args()
    if a.action=='pressure':
        for scope in a.scopes:
            pressure(scope)
    elif a.action=='freeze':
        freeze(a.scopes)
    else:
        globals()[a.action]()
