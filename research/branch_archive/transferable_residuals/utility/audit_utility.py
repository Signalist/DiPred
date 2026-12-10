"""Audit real-data identities, completed updates, inference ingredients and experiment receipts."""
import hashlib
import json
import subprocess
from pathlib import Path
import pandas as pd
import torch
from issue_basis import ROOT
from utility_net import UtilityNet
from defect_net import DefectNet
from dynamics import Evolution
from common import ROOT as REF
from fit_state import WEIGHTS
from law import ROOT as LAW
from flow import CHECKPOINT,PROTOCOL,sha
from state_data import file_hash


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    inputs=json.loads((REF/'inputs.json').read_text())
    prior=json.loads(PROTOCOL.read_text())['frozen']['packaged_checkpoint_sha256']
    assert sha(CHECKPOINT)==prior
    record=dict(observation='past 20 observed; one frozen sign=0 trajectory with four native denoising evaluations',
                modes={'wide':'8 members, four NFE and 4 antithetic pairs, frozen exact noise seed 19341',
                  'BIV':'one direct centre read plus one frozen risk scale; zero flow members',
                  'path_defect':'one batch of 20 local transition evaluations on issued histories; no recursive backbone'},
                source={'fit':dict(windows=899,files=31,conditions=7,cache=inputs['fit']['cache']),
                        'source_selection':dict(windows=60,files=15,conditions=3,cache=inputs['source_selection']['cache'])},
                native_sha256=prior,sha256={},trainable={})
    for f in [LAW/'law_all.pt',LAW.parent/'full_field_context/risk_Lwide_42.pt',WEIGHTS/'direct_long_42_best.pt',
              WEIGHTS/'normalization.pt',REF/'inputs.json',ROOT.parent.parent/'residual_campaign/budget_correlated_72_full_4800.pt',
              *sorted((ROOT.parent/'mean').glob('biv_4?_2250.pt'))]:
        record['sha256'][str(f.relative_to(ROOT.parent.parent))]=digest(f)
    for pat in ['*.py','*.pt','*coefficients*.json','*anchored.json','utility_hindcast_*.json','*freeze.sha256','*e3.sha256','utility_env.sh','UTILITY_DESIGN.md','HINDCAST_PROTOCOL.md']:
        for f in sorted(ROOT.glob(pat)):record['sha256'][f.name]=digest(f)
    for arm in ['utility','direct','defmix','defdirect','evolution']:
        net=Evolution() if arm=='evolution' else DefectNet(arm) if arm.startswith('def') else UtilityNet(arm)
        record['trainable'][arm]=sum(p.numel() for p in net.parameters())
    (ROOT/'UTILITY_IDENTITIES.json').write_text(json.dumps(record,indent=2))
    runs=[]
    for p in sorted(ROOT.glob('utility_*_curve.csv')):
        d=pd.read_csv(p)
        key=p.stem[len('utility_'):-len('_curve')]
        if key.startswith('evolution'):
            last=2400;batch=32;obs='real measured next increment, source observed-only MSE selects'
            sel=d['source_observed_mse'].idxmin();score=d.loc[sel,'source_observed_mse']
            arm='evolution';seed=42 if key in ('evolution','evolution_5conditions') else int(key.split('_')[-1])
        else:
            last=1800;batch=4;obs='point MSE or directional projection loss; source mean/worst condition ratio selects'
            sel=d.selection.idxmin();score=d.loc[sel,'selection']
            arm,seed=key.rsplit('_',1);seed=int(seed)
        if d.step.max()!=last:continue
        runs.append(dict(run_id=key,status='COMPLETE',arm=arm,seed=seed,optimizer_updates=last,batch=batch,
            supervision=obs,selected_step=int(d.loc[sel,'step']),source_metric=score,seconds=float(d.seconds.max()),
            cost_scope='wall time under shared load',raw=p.name))
    tiny=json.loads((ROOT/'utility_e0.json').read_text())['real_tiny']
    for arm,seq in tiny.items():runs.append(dict(run_id='E0_'+arm,status='COMPLETE',optimizer_updates=len(seq),tiny=True,
         initial_objective=seq[0][0],end_objective=seq[-1][0],raw='utility_e0.json'))
    with (ROOT/'UTILITY_EXPERIMENTS.jsonl').open('w') as f:
        for r in runs:f.write(json.dumps(r,allow_nan=False)+'\n')
    (ROOT/'UTILITY_BUDGET.json').write_text(json.dumps(dict(completed_optimizer_updates=sum(r['optimizer_updates'] for r in runs),completed_iterative_runs=len(runs),
        fit_linear_transition_patches_per_model=524288,global_ridge_solves='fit only; six or two scalar coefficients per arm and seed; not optimizer updates',
        training_gpu='shared A100-SXM4-80GB',frozen_wide_cache_windows=959,teacher_calls=0),indent=2))


if __name__=='__main__':main()
