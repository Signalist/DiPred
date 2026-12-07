"""Consolidate run metadata, source/confirmation access and bounded resource use."""
import csv
import json
import os
import subprocess
import time
from pathlib import Path
import pandas as pd
from registry import ROOT,read,save,sha,CACHE

def gitref(eid):
    return read(ROOT/"runs"/eid/"receipt.json")["commit"]

def main():
    work=ROOT/'runs'
    rows=list(csv.DictReader((ROOT/'results.tsv').open(),delimiter='\t'))
    extra=[]
    for sub in sorted(work.glob('*/receipt.json')):
        r=read(sub)
        if r['experiment_id'].startswith('P'):continue
        role='D' if r['experiment_id'].startswith('D') else 'audit'
        result='NA'
        if r['status']=='measured' and role=='D':
            d=pd.read_csv(work/'locked/fresh_prob.csv.gz')
            result=float(d[d.arm=='direct_task'].groupby(['file','query']).crps.mean().mean())
        extra.append(dict(experiment_id=r['experiment_id'],hypothesis_id=r['hypothesis_id'],parent=r['parent'],commit=r['commit'],
            metric=('fixed-task six-query mean CRPS, fresh' if role=='D' else 'integrity'),value=result,
            status=('keep' if r['status']=='measured' else 'crash'),receipt=str(sub.relative_to(ROOT)),
            wall_seconds=r['wall_seconds'],reason=r.get('error','locked comparisons and independent verification'),next='See decisions.md'))
    for eid,hyp,commit,parent,metric,val,file,reason in [
        ('D-source','H4','aed95308','P06','six-query CRPS validation',read(ROOT/'risk_lock.json')['source_only_six_query_crps']['direct_task'],'risk_lock.json','Select the direct fixed-task comparator on source; retain every locked law.'),
        ('D-components','H4','b208ab59','D01','descriptive empirical decomposition','NA','runs/locked/posthoc.json','Direct task location explains the major peak CRPS shift. No new selection.'),
        ('P-refit','H2',gitref('P06'),'P06','source physical MSE',read(ROOT/'runs/independent_refit/summary.json')['mse'],'runs/locked/cli_replay.json','Independent refit matches coefficients and source score.'),
        ('CLI-single-batch','audit','b208ab59','A02','matched-release implementation','NA','runs/locked/cli_replay.json','An initial comparison used different batch sizes; resolved by same-size independent issue, retaining cross-size sensitivity.')]:
        extra.append(dict(experiment_id=eid,hypothesis_id=hyp,commit=commit,parent=parent,metric=metric,value=val,status='keep',receipt=file,reason=reason,next='Archive.'))
    for row in rows:row.update(metric='physical MSE, source validation',value=row['mse'])
    failure=dict(experiment_id='prep-source-1',parent='root',hypothesis_id='release',commit='a4aa608c',
        metric='none',value='NA',status='crash',receipt='runs/preparation/source.log',
        reason='Inconsistent batch shape when comparing direct release to archive',next='Reissue old simulations at their original batch size.')
    pd.DataFrame([failure,*rows,*extra]).to_csv(ROOT/'campaign_ledger.tsv',index=False,sep='\t')
    access=[]
    for r in rows:
        obs=read(ROOT/r['receipt'])
        access.append(dict(experiment=r['experiment_id'],role='validation',purpose='source selection or matched control',score_passes=1,
            commit=obs['commit']))
    for s in ('validation','outer','fresh','old_panel'):
        access.append(dict(experiment='D01',role=s,purpose='locked P+D scoring',score_passes=1))
        access.append(dict(experiment='A02',role=s,purpose='independent replay',score_passes=1))
    access.append(dict(experiment='source risk lock',role='validation',purpose='source-only fixed query comparison before external scoring',score_passes=1))
    access.append(dict(experiment='independent refit',role='validation',purpose='repeat after lock',score_passes=1))
    pd.DataFrame(access).to_csv(ROOT/'access.csv',index=False)
    cost=[]
    split=read(ROOT/'frozen_eval/splits.json')
    for role,records in split.items():
        meta=read(ROOT/'frozen_eval'/('data_'+role+'.json'))
        for rec,rep in zip(records,meta):
            actual=len(rec['origins'])
            if rec['kind']=='simulation':
                import torch
                actual=len(torch.load(rec['path'],map_location='cpu')['x'])
            cost.append(dict(role=role,file=rec['file'],rate=rec['rate'],actual_preparation_full_native_denoises=4*actual,
                **rep['cost']))
    pd.DataFrame(cost).to_csv(ROOT/'cost.csv',index=False)
    base=Path(os.environ['DIPRED_TS_ROOT'])
    folder_size=lambda p:int(subprocess.check_output(['du','-sb',str(p)]).split()[0])
    storage=sum(folder_size(p) for p in [CACHE,base/'.cache/error-context-deps',base/'.cache/autoresearch-upstream',base/'.cache/scientist-v2',ROOT])
    start=int(subprocess.check_output(['git','-C',str(ROOT),'show','-s','--format=%ct','a4aa608c']))
    save(ROOT/'resource_usage.json',dict(single_gpu='A100-SXM4-80GB',new_storage_bytes=storage,shared_data_excluded=True,
        reservation_hours_upper=(time.time()-start+600)/3600,upper_bound_note='Entire elapsed interval plus 10 minutes for initial replay and metadata setup; actual GPU kernels occupy less.',
        training_exposure=676,screen_runs=len(rows),source_trajectory_count=len({(r['domain'],r['file']) for r in split['fit']}),
        stochastic_new_training=False,paid_compute_or_external_experiment_api_calls=0,screen_budget=read(ROOT/'budget.json')))
if __name__=='__main__':main()
