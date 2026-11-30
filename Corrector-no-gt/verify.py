"""Numerical and lineage checks for the scored forecast protocol and the final artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analog import Templates
from bridge import Bridged,bridge_term
from final_score import LOCK,recipe
from flow import ROOT,RESULTS,Native,cases,fields,records,sha
from motion_bank import Sampler
from predict import forecast
from score import load


def numerics():
    native=Native()
    init=fields(cases('development',[400],400)[:2],0,20)
    sampler=Sampler()
    ep=sampler.episode(init,22)
    ordered=sampler.innovation(ep,20,'resordered',22)
    shuffled=sampler.innovation(ep,20,'resperm',22)
    multiset=(ordered.sort(2).values-shuffled.sort(2).values).abs().max().item()
    assert multiset==0
    tiny=float(ordered.mean(2).norm()/ordered.norm())
    assert tiny<.0002
    # The signed residual changes reference exactly if a common valid time is reissued.
    p=native(init)
    h=torch.cat((init[:,:,10:],p[:,:,:10]),2)
    p2=native(h)
    y=fields(cases('development',[400],400)[:2],30,10)
    rebase=((y-p2[:,:,:10])-(y-p[:,:,10:])-(p[:,:,10:]-p2[:,:,:10])).abs().max().item()
    assert rebase<1e-6
    validate=forecast(init,'analogsplit',40,20,42)
    act=load('analogsplit',20,42)
    q0=p+act(init,init,p,0)
    b=native(q0.contiguous())
    q1=b+act(init,q0,b,20)
    replay=(validate.cuda()-torch.cat((q0,q1),2)).abs().max().item()
    assert replay<1e-6
    action=Bridged('bridgeon',42,sampler)
    bound=action.boundary
    anchor=bound['prior'][ep[2],ep[1],0].float()*ep[0][-1][:,None,None,None]
    h0=init.clone()
    h0[:,:,-1]=2*p[:,:,0]-p[:,:,1]+anchor
    congruence=float(bridge_term(h0,p,ep,0,bound).abs().max())
    assert congruence<1e-6
    shapes=Templates()
    held=[r['group'] for r in records('train')[:2]]
    ix=shapes.context(init,held)[0].tolist()
    assert all(shapes.groups[j]!=g for ids,g in zip(ix,held) for j in ids)
    payload=dict(exact_innovation_multiset_max_abs=multiset,mean_leak_relative_norm_after_fp16=tiny,
                 same_target_rebase_absolute_error=rebase,public_entrypoint_two_block_replay_abs=replay,
                 coincident_boundary_reference_bridge_abs=congruence,training_re_exclusion=True)
    (RESULTS/'numerical_audit.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(payload,flush=True)


def products():
    locked=json.loads(LOCK.read_text())
    locked.pop('utc')
    assert locked==json.loads(json.dumps(recipe()))
    assert json.loads((RESULTS/'test_completion.json').read_text())['freeze_sha256']==sha(LOCK)
    count=0
    maxerr=0
    for split in ['development','test']:
        part=RESULTS/split
        for p in sorted(part.glob('*_windows.csv')):
            tag=p.name[:-12]
            win=pd.read_csv(p)
            meta=json.loads((part/(tag+'.json')).read_text())
            fr=pd.read_csv(part/(tag+'_frames.csv'))
            assert len(fr)==24*400 and len(win)==24*20
            assert len(fr.drop_duplicates(['file','start','lead']))==len(fr)
            assert len(win.drop_duplicates(['file','start','first']))==len(win)
            assert fr.file.nunique()==12 and win.finite.eq(1).all()
            assert np.isfinite(fr[['u','v','mse']]).all().all()
            e=float((win.mse-win.mean_error-win.fluct_error).abs().max())
            assert e<2e-8
            maxerr=max(maxerr,e)
            compare=fr[fr.lead<=200].mse.mean()
            assert abs(compare-meta['mse200'])<1e-8
            count+=1
        assert (RESULTS/(split+'_distribution_summary.csv')).is_file()
    expected={(a,20,42) for a in locked['point']}
    expected.update((a,20,k) for a in ('analogsplit','analogdiagonal') for k in locked['alternate_seeds'])
    expected.update((a,s,42) for a in locked['short_stride_methods'] for s in locked['short_strides'])
    exp={(d['arm'],d['stride'],d['seed']) for p in (RESULTS/'test').glob('*.json') for d in [json.loads(p.read_text())]}
    assert exp==expected
    dist=pd.read_csv(RESULTS/'test_distribution.csv')
    assert set(dist.arm)==set(locked['distribution']) and len(dist)==len(locked['distribution'])*24*20
    assert np.isfinite(dist.select_dtypes('number')).all().all()
    result=dict(frozen_files=len(locked['files']),forecast_tables=count,historical_configurations=len(expected),
                max_mse_decomposition_absolute_error=maxerr,nonfinite_scored_blocks=0,
                release_artifact='predict.py',test_evaluation_finished=True)
    (RESULTS/'result_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['numerics','products'])
    args=a.parse_args()
    with torch.no_grad():
        (numerics if args.mode=='numerics' else products)()
