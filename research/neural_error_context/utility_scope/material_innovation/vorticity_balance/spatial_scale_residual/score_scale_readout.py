"""Verify matched fits and score the full physical forecast against the frozen references."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt, verify
from fit_scale_readout import ANCHOR_LABEL, ARMS, EXPERTS, OUT, REFERENCES, ROOT, STEPS
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import METRICS

DISPLAY = {'native':'Native DiPred','simple_refit':'SimpleRes',ANCHOR_LABEL:'Frozen expert mixture',
           'native_signed':'Native and signed context','motion_signed':'Observed motion query',
           'native_motion_support':'Native and motion context','amplitude_only':'Local amplitude only'}


def checked_fits(seed, reference):
    work = OUT/str(seed)
    r = verify(work)
    assert r['updates'] == 3*len(ARMS)*STEPS[-1] and len(r['fits']) == 3*len(ARMS)
    assert r['native_denoises'] == r['new_confirmation_opened'] == 0
    assert r['definition'] == sha_file(work/'definition.json')
    for key, h in r['fits'].items():
        path = work/key
        assert h == sha_file(path/'receipt.json')
        run = verify(path)
        assert run['definition'] == r['definition'] and run['updates'] == STEPS[-1]
        curve = checked(path,'train.csv')
        assert len(curve) == STEPS[-1] and curve[['query_grad','support_grad']].iloc[1].gt(0).all()
        assert curve.delta_energy.iloc[0] == 0 and curve.temporal_mean_defect.max() < 2e-7
    draws = checked(work,'draws.csv.gz')
    assert draws.groupby('fold').source_row.nunique().to_list() == [176,168,152]
    assert draws.groupby(['fold','step']).source_row.nunique().eq(8).all()
    swap = checked(work, 'mismatch.csv')
    assert swap.boundary.ne(swap.mismatched_boundary).all()
    score = checked(work,'physical_leads.csv.gz')
    anchor_parity(score,reference[reference.checkpoint.eq(480)],ANCHOR_LABEL,'expert_aligned')
    assert score.query('arm==@ANCHOR_LABEL').file.nunique()==16
    reference = reference.query('arm=="frozen" and scope=="measured_original"')
    assert set(reference.file) == set(score.file) and len(reference) == 1280
    physical = pd.concat((score, reference.assign(arm='frozen_inverse_mse', seed=seed)), ignore_index=True)
    action = checked(work,'action_leads.csv.gz').assign(seed=seed)
    np.testing.assert_allclose(action.reference_mse-action.twice_alignment+action.action_energy,
                               action.corrected_mse, rtol=3e-6, atol=2e-9)
    return physical, action, sha_file(work/'receipt.json')


def report(seeds):
    assert len(set(seeds)) == len(seeds)
    reference = checked(EXPERTS,'physical_leads.csv.gz').query('scope=="measured_original"')
    runs = [checked_fits(seed, reference) for seed in seeds]
    raw = pd.concat([r[0] for r in runs], ignore_index=True)
    action = pd.concat([r[1] for r in runs], ignore_index=True)
    keys = ['seed','scope','file','boundary','rate','checkpoint','arm','lead']
    assert not raw.duplicated(keys).any()
    out = ROOT/('readout_score_'+'_'.join(map(str,seeds)))
    out.mkdir(exist_ok=True)
    pairs = [(arm,ANCHOR_LABEL) for arm in ARMS]
    pairs.extend((ARMS[0], name) for name in (*ARMS[1:],*REFERENCES,'frozen_inverse_mse'))
    result = fit_scores(raw, pairs, STEPS)
    result.to_csv(out/'paired.csv',index=False)
    if len(seeds)>1:
        pd.concat([fit_scores(r[0],pairs,STEPS).assign(seed=s) for s,r in zip(seeds,runs)]).to_csv(
            out/'by_seed.csv',index=False)
    detail = raw.assign(middle10=raw.mse.where(raw.lead.between(6,15)))
    columns = [*METRICS,'middle10','fluctuation','fluct_corr']
    group = detail.groupby(['arm','checkpoint','rate','file'])[columns].mean()
    group.groupby(level=['arm','checkpoint','rate']).mean().to_csv(out/'absolute.csv')
    view = action.assign(lead_block=pd.cut(action.lead,[0,5,15,20], labels=['first5','middle10','last5']))
    terms = ['reference_mse','twice_alignment','action_energy','corrected_mse']
    frames = []
    for block, part in (('full',view), *view.groupby('lead_block',observed=True)):
        table = part.groupby(['arm','file'])[terms].mean().groupby(level='arm').mean()
        table['cosine'] = .5*table.twice_alignment/np.sqrt(table.reference_mse*table.action_energy)
        table['gain_pct'] = 100*(1-table.corrected_mse/table.reference_mse)
        frames.append(table.assign(lead_block=block).reset_index())
    pd.concat(frames).to_csv(out/'alignment.csv',index=False)
    show = raw[raw.checkpoint.isin((0,STEPS[-1])) & raw.arm.isin(DISPLAY)]
    table = show.groupby(['rate','arm','lead','file']).mse.mean().groupby(level=['rate','arm','lead']).mean()
    curves = []
    for r in (1,2):
        q = table.xs(r,level='rate').unstack('arm')
        assert q.index.tolist() == list(range(1,21))
        render(q,{k:v for k,v in DISPLAY.items() if k in q},out/f'rate{r}')
        curves.append(q.reset_index().assign(rate=r))
    figures = sorted(out.glob('*.png'))
    assert len(figures)==4 and all(Image.open(p).size==(1500,600) for p in figures)
    pd.concat(curves).to_csv(out/'curves.csv',index=False)
    save_receipt(out,'receipt.json', code=sha_file(Path(__file__)), seeds=list(seeds),
                 fits={str(s):r[2] for s,r in zip(seeds,runs)}, experts=sha_file(EXPERTS/'receipt.json'),
                 windows=64, files=16, native_denoises=0, new_confirmation_opened=0)
    print(result.query('view=="full" and rate==0 and metric=="mse"')[[
        'arm','reference','checkpoint','effect_pct','group_lo','group_hi']].round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seeds', nargs='+', choices=(42,7,109), type=int, default=[42])
    report(cli.parse_args().seeds)
