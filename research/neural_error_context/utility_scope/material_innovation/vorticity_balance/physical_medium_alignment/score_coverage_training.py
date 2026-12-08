"""Verify exact training slots and compare physical curves with stronger archived forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt, verify
from fit_medium_coverage import ARMS, BASE, EXPERTS, OUT, ROOT, SCOPES, STEPS
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import METRICS

PREVIOUS=ROOT.parent/'orthogonal_dynamics_after_span/fits/42'
DISPLAY={'native':'Native DiPred','simple_refit':'SimpleRes',BASE:'Frozen expert mixture',
         'span_anchor':'Previously fitted span','previous_orthogonal':'Published development orthogonal readout',
         'piv_signed':'Measured training','cfd_signed':'Numerical training',
         'mixed_signed':'Mixed training','mixed_motion':'Mixed motion control'}


def one(seed):
    place=OUT/str(seed)
    r=verify(place)
    assert r['updates']==12*STEPS[-1] and len(r['fits'])==12 and r['native_denoises']==0
    for path,identity in r['fits'].items():
        fit=verify(place/path)
        assert sha_file(place/path/'receipt.json')==identity
        assert fit['parameters']==33720 and fit['updates']==STEPS[-1]
        logs=checked(place/path,'train.csv')
        assert logs.mean_defect.max()<2e-7 and logs.energy.iloc[0]==0
    source=checked(place,'source_pairs.csv')
    assert source.groupby('fold').size().to_list()==[36,36,48]
    assert source.groupby(['fold','file']).mixed_cfd.sum().eq(2).all()
    use=checked(place,'draws.csv.gz')
    x=use.pivot(index=['fold','step','rank'],columns='arm',values='pair')
    assert x.nunique(axis=1).eq(1).all()
    assert use.groupby(['fold','arm']).pair.nunique().to_list()==[36]*8+[48]*4
    out=checked(place,'physical_leads.csv.gz')
    match=['scope','fold','file','boundary','rate','arm','checkpoint','lead']
    assert not out.duplicated(match).any()
    return out,checked(place,'action_leads.csv.gz'),sha_file(place/'receipt.json')


def run(seeds):
    vals=[one(s) for s in seeds]
    earlier=checked(PREVIOUS,'physical_leads.csv.gz').query('scope in @SCOPES')
    stronger=pd.concat((earlier.query('arm=="span_anchor" and checkpoint==0'),
                        earlier.query('arm=="orthogonal_recurrent" and checkpoint==480')
                        .assign(arm='previous_orthogonal',checkpoint=0)),ignore_index=True)
    old=checked(EXPERTS,'physical_leads.csv.gz').query('scope in @SCOPES and arm=="frozen"').assign(arm='frozen_inverse')
    complete=[]
    for seed,(fit,_,_) in zip(seeds,vals):
        anchor_parity(fit,earlier,BASE,BASE)
        complete.append(pd.concat((fit,stronger.assign(seed=seed),old.assign(seed=seed)),ignore_index=True))
    raw=pd.concat(complete,ignore_index=True)
    out=ROOT/('coverage_score_'+'_'.join(map(str,seeds)))
    out.mkdir(exist_ok=True)
    comparisons=[(a,BASE) for a in ARMS]
    comparisons+=[(a,b) for a in ARMS[:3] for b in ('span_anchor','previous_orthogonal','native','simple_refit','frozen_inverse')]
    comparisons+=[('mixed_signed',b) for b in (ARMS[0],ARMS[1],ARMS[-1])]
    score=fit_scores(raw,comparisons,STEPS)
    score.to_csv(out/'paired.csv',index=False)
    if len(seeds)>1:
        pd.concat([fit_scores(v,comparisons,STEPS).assign(seed=s) for s,v in zip(seeds,complete)]).to_csv(out/'by_seed.csv',index=False)
    absolute=raw.groupby(['scope','rate','arm','checkpoint','file'])[list(METRICS)].mean().groupby(level=[0,1,2,3]).mean()
    absolute.to_csv(out/'absolute.csv')
    actions=pd.concat([v[1] for v in vals],ignore_index=True)
    cols=['reference_mse','twice_alignment','action_energy','corrected_mse']
    np.testing.assert_allclose(actions.reference_mse-actions.twice_alignment+actions.action_energy,
                               actions.corrected_mse,rtol=3e-6,atol=2e-9)
    actions=actions.groupby(['scope','arm','file'])[cols].mean().groupby(level=[0,1]).mean()
    actions['cosine']=actions.twice_alignment/(2*np.sqrt(actions.reference_mse*actions.action_energy))
    actions.to_csv(out/'alignment.csv')
    curves=[]
    show=raw[raw.checkpoint.isin((0,STEPS[-1]))&raw.arm.isin(DISPLAY)]
    for (scope,cadence),data in show.groupby(['scope','rate']):
        packed=data.groupby(['arm','lead','file']).mse.mean().groupby(level=[0,1]).mean().unstack('arm')
        assert packed.index.tolist()==list(range(1,21))
        render(packed,{k:v for k,v in DISPLAY.items() if k in packed},out/f'{scope}_{cadence}')
        curves.append(packed.reset_index().assign(scope=scope,rate=cadence))
    pd.concat(curves,ignore_index=True).to_csv(out/'curves.csv',index=False)
    figs=list(out.glob('*.png'))
    assert len(figs)==8 and all(Image.open(f).size==(1500,600) for f in figs)
    save_receipt(out,'receipt.json',code=sha_file(Path(__file__)),seeds=list(seeds),
                 source_runs={str(s):v[2] for s,v in zip(seeds,vals)}, stronger_reference=sha_file(PREVIOUS/'receipt.json'),
                 windows_each=64,new_native_denoises=0,new_confirmation_opened=0)
    print(score.query('view=="full" and metric=="mse" and rate==0 and checkpoint==240 and '
                      'reference in ["issued_experts","mixed_motion","previous_orthogonal","span_anchor"]')[[
        'scope','arm','reference','effect_pct','group_lo','group_hi']].round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,choices=(42,7,109),default=[42,7,109])
    run(p.parse_args().seeds)
