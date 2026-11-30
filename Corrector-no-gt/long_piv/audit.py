"""Verify independent roles, full horizons, numerical equality and the archived DiPred regression."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .portable import verified
from .io_data import RESULTS,ROOT,SEEDS,role_ids
from .targets import COHORTS
from .evaluate import SYSTEMS,COMMON,LEGACY
from .correction import ARMS
from .analyze import PERIODS,PAIRS


def audit():
    seal=verified()
    details={}
    worst_mean=worst_energy=worst_matched=arch_delta=arch_relative=0.
    windows_total=frames_total=0
    checked_windows=failed_windows=0
    regression_before_amendment={}
    for domain in COHORTS:
        records=seal['cohorts'][domain]
        meta=json.loads((RESULTS/f'sources_{domain}.json').read_text())
        keys={(r['file'],k) for r in records for k in r['starts']}
        assert set((r['file'],r['start']) for r in meta)==keys
        assert len(set(r['prefix_sha256'] for r in meta))==len(meta)
        assert len(set(r['target_sha256'] for r in meta))==len(meta)
        count=0
        for s in SYSTEMS:
            for seed in SEEDS:
                tag=f'{domain}_{s}_{seed}'
                report=json.loads((RESULTS/f'audit_{tag}.json').read_text())
                worst_mean=max(worst_mean,report['max_normalized_common_mean_rms'])
                worst_energy=max(worst_energy,report['max_normalized_common_energy_gap'])
                worst_matched=max(worst_matched,report['max_normalized_matched_energy_gap'])
                ac=pd.read_csv(RESULTS/f'common_audit_{tag}.csv.gz')
                assert len(ac)==len(keys)*40 and not ac.duplicated(['file','start','first']).any()
                flags=ac[['normalized_mean_gap','normalized_energy_gap','normalized_matched_gap']].max(axis=1)<1e-4
                assert (flags==ac.original_threshold_pass).all()
                assert int((~flags).sum())==report['windows_over_frozen_tolerance']
                failed_windows+=int((~flags).sum());checked_windows+=len(ac)
                if report['comparison_to_pre_amendment_scores']:
                    regression_before_amendment[tag]=report['comparison_to_pre_amendment_scores']
                expected=set((LEGACY if s.startswith('legacy') else ARMS)+COMMON)
                if s=='fno_cylinder' and seed==7:
                    expected.update(['persistence','prefix_mean'])
                w=pd.read_csv(RESULTS/f'windows_{tag}.csv.gz')
                assert set(w.arm)==expected
                assert set(zip(w.file,w.start))==keys
                assert len(w)==len(expected)*len(keys)*40
                assert not w.duplicated(['arm','file','start','first']).any()
                assert np.allclose(w.mse,w.mean_error+w.fluct_error,atol=1e-12,rtol=5e-5)
                assert w['first'].min()==1 and w['first'].max()==781
                frames=pd.read_csv(RESULTS/f'frames_{tag}.csv.gz')
                assert len(frames)==len(w)*20 and np.isfinite(frames.mse).all()
                frames_total+=len(frames);windows_total+=len(w)
                count+=1
                if domain=='naca' and s=='legacy_dipred':
                    for current,prior in [('plus','direction_plus'),('minus','direction_minus'),('center','distill')]:
                        old=pd.read_csv(ROOT.parent/'residual_evolution'/'results'/f'windows_{prior}_{seed}.csv.gz')
                        old=old[old.start==40].set_index(['file','first']).mse.sort_index()
                        new=w[w.arm==current].set_index(['file','first']).mse.sort_index()
                        assert old.index.equals(new.index)
                        arch_delta=max(arch_delta,float((old-new).abs().max()))
                        arch_relative=max(arch_relative,float(((old-new).abs()/old).max()))
        details[domain]=dict(tracks=len(records),regimes=len({r['re'] for r in records}),starts=len(keys),
                             native_steps=800,system_seed_runs=count)
    p=pd.read_csv(RESULTS/'comparisons.csv.gz')
    for domain in COHORTS:
        for sys in SYSTEMS:
            q=p[(p.domain==domain)&(p.system==sys)&(p.scope=='average')&(p.arm=='plus')&
                (p.reference=='minus')&(p.metric=='mse')]
            assert set(q.span)==set(PERIODS) and (q.n==details[domain]['regimes']).all()
            assert q.effect.notna().all()
            if domain=='shang':
                assert q.low95.isna().all()
    assert arch_relative<.001,arch_relative
    primary_crosscheck={}
    primary_data=pd.concat([pd.read_csv(RESULTS/f'windows_cylinder_fno_cylinder_{seed}.csv.gz') for seed in SEEDS])
    for label,left,right in [('mean200',1,200),('tail200',161,200)]:
        selected=primary_data[primary_data['first'].between(left,right)]
        for arm,ref in [('plus','minus'),('center','native')]:
            a,b=[selected[selected.arm==k].groupby('re').mse.mean().sort_index().to_numpy() for k in (arm,ref)]
            assert len(a)==len(b)==20
            effect=100*(1-a.sum()/b.sum())
            leave=100*(1-(a.sum()-a)/(b.sum()-b))
            q=p[(p.domain=='cylinder')&(p.system=='fno_cylinder')&(p.scope=='average')&
                (p.span==label)&(p.arm==arm)&(p.reference==ref)&(p.metric=='mse')].iloc[0]
            assert abs(q.effect-effect)<1e-5
            primary_crosscheck[f'{label}:{arm}/{ref}']=dict(effect=effect,number_favorable=int((a<b).sum()),
                leave_one_re_out_min=leave.min(),leave_one_re_out_max=leave.max())
    hs=pd.read_csv(RESULTS/'precision_summary.csv')
    assert len(hs)==len(COHORTS)*2*len(PERIODS)
    assert hs.max_normalized_mean.max()<1e-10 and hs.max_normalized_energy.max()<1e-10
    assert (hs.identifiable_windows<=hs.windows).all()
    assert all(f'cylinder_fno_cylinder_{s}' in regression_before_amendment for s in SEEDS)
    result=dict(cohorts=details,frozen_common_windows=checked_windows,over_frozen_tolerance=failed_windows,
                primary_direct_crosscheck=primary_crosscheck,original_scorer_crosscheck=regression_before_amendment,window_rows=windows_total,frame_rows=frames_total,
                max_common_mean_gap_normalized=worst_mean,max_common_energy_gap_normalized=worst_energy,
                max_equal_energy_control_gap_normalized=worst_matched,archived_dipred_max_absolute_window_mse_delta=arch_delta,
                archived_dipred_max_relative_window_mse_delta=arch_relative,old_test_used=False)
    (RESULTS/'release_audit.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    audit()
