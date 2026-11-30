"""Audit data provenance, algebra, paired release coverage and pre-confirmation seals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from flow import RAW, SOURCE, PROTOCOL, CHECKPOINT, records, Native, fields, cases
from spatial_subspace.common import Background
from .core import ROOT, OUT, WEIGHTS
from .sensitivity import LeadingModes
from .intervention import residualize, equal_norm
from .propagate import ModalMemory
from . import controlled, deformation, shear


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def provenance():
    logged=[]
    for split in ['train','development']:
        for row in records(split):
            p=RAW/row['file']
            with h5py.File(p,'r') as h:
                dt=np.diff(h['t'][:]);unit=h['t'].attrs.get('units','unspecified')
                logged.append(dict(file=p.name,split=split,group=row['group'],frames=len(dt)+1,
                    dt_median=float(np.median(dt)),dt_min=float(dt.min()),dt_max=float(dt.max()),
                    t_unit=str(unit),sha256=sha(p)))
    d=pd.DataFrame(logged)
    assert d.file.nunique()==58 and d.sha256.nunique()==58
    d.to_csv(OUT/'data_provenance.csv',index=False)
    archive=json.loads((SOURCE/'metadata/manifest.json').read_text())
    protocol=json.loads(PROTOCOL.read_text())
    used=set(row['file'] for rows in protocol['records'].values() for row in rows)
    missing=set(p.name for p in RAW.glob('*.h5'))-used
    deps={str(k):sha(p) for k,p in dict(backbone=CHECKPOINT,protocol=PROTOCOL,
        templates=ROOT.parent/'models/flow_templates.pt',background=ROOT.parent/'models/analogsplit_s20_seed42_r1.pt',
        diagonal=ROOT.parent/'models/analogdiagonal_s20_seed42_r1.pt').items()}
    state=dict(base_commit='f2daceda39cc5fc3f14ac080a76500935aee5cc3',dependency_hashes=deps,
              outside_70_records=sorted(missing),upstream_calibration=archive['groups']['calibration'],
              upstream_duplicates=archive['duplicates'],no_historical_test_truth_read=True)
    (OUT/'input_audit.json').write_text(json.dumps(state,indent=2)+'\n')


def algebra():
    torch.manual_seed(51)
    z=torch.randn(2,2,20,8,16,dtype=torch.float64)
    mu=z.mean(2,keepdim=True)
    m=ModalMemory(z,mu,200);f=m.sequence('ordered',z,0).double();r=m.sequence('reversed',z,0).double()
    even,odd=(f+r)*.5,(f-r)*.5
    rel=(even*odd).sum((1,3,4)).abs()/f.square().sum((1,3,4)).clamp_min(1e-10)
    assert rel.max()<2e-7
    c=torch.randn_like(z);d=residualize(odd,c);pc=c-c.mean(2,keepdim=True)
    delta=((pc+d).square()-(pc-d).square()).mean((2,3,4))
    assert d.mean(2).abs().max()<1e-13 and delta.abs().max()<1e-12
    val=torch.diag(torch.tensor([.01,.03,.05,.08,.15,.24,.32,.4],dtype=torch.float64)).requires_grad_()
    test=torch.arange(32,dtype=torch.float64).reshape(8,4).cos()
    def loss(g):
        u,*_=LeadingModes.apply((g+g.T)*.5)
        return ((u*test).sum(0)).square().sum()
    assert torch.autograd.gradcheck(loss,(val,),atol=5e-5)
    g=torch.eye(8,requires_grad=True);q,ok,*_=LeadingModes.apply(g)
    ((q*q).sum()*ok).backward();assert not ok and (g.grad==0).all()
    (OUT/'algebra.json').write_text(json.dumps(dict(mode_gradcheck=True,tied_modes_excluded=True,
            max_relative_even_odd_inner_product=rel.max().item(),equal_energy_window_difference=delta.abs().max().item()),indent=2)+'\n')


def files():
    expected={42:set('native analogsplit analogdiagonal C D E'.split()),109:set('C D E'.split()),7:set()}
    for seed in expected:
        expected[seed].update('A frame prior shared frame_norm prior_norm shared_norm scalar scalar_lock frame_norm_lock frame_lock flat stage distill distill_lock'.split())
        expected[seed].update('direction_'+v for v in 'plus minus shuffle energy fixed shared early late'.split())
    for seed in (42,109):expected[seed].update(['rank2','half','matched'])
    expected[42].update('prop_'+v for v in 'ordered reversed shuffle shared diagonal blockreset reencode bridge meanlock parity even null paritylock evenlock'.split())
    expected[42].update('ar_'+v for v in 'direct within rebased scrambled smooth locked'.split())
    total=0;max_decomp=0.;matched_rows=set()
    for seed,arms in expected.items():
        for arm in arms:
            fw=pd.read_csv(OUT/f'windows_{arm}_{seed}.csv.gz')
            ff=pd.read_csv(OUT/f'frames_{arm}_{seed}.csv.gz')
            assert len(fw)==744 and len(ff)==14880,(arm,seed,len(fw),len(ff))
            assert not fw.duplicated(['file','first','start']).any() and not ff.duplicated(['file','lead','start']).any()
            for start,frames in [(40,800),(400,440)]:
                sub=ff[ff.start==start];assert set(sub.lead)==set(range(1,frames+1)) and sub.file.nunique()==12
            assert set(fw.method)=={arm} and set(fw.seed)=={seed}
            assert np.isfinite(fw.select_dtypes('number')).all().all() and np.isfinite(ff.select_dtypes('number')).all().all()
            assert np.allclose(fw.mse,fw.mean_error+fw.fluct_error,rtol=4e-6,atol=1e-11)
            max_decomp=max(max_decomp,np.max(abs(fw.mse-fw.mean_error-fw.fluct_error)))
            ff['first']=1+20*((ff.lead-1)//20)
            ff['mse']=(ff.u_mse+ff.v_mse)/2
            ix=['file','start','first'];v=ff.groupby(ix).mse.mean()
            assert np.allclose(v,fw.set_index(ix).mse.reindex(v.index),rtol=3e-6,atol=1e-10)
            total+=1;matched_rows.add((arm,seed))
    for seed in (42,109,7):
        for stem,count in [('directional_common',5760),('position_diagnostic',480)]:
            path=OUT/(f'{stem}_{seed}.csv'+('.gz' if stem=='directional_common' else ''))
            assert len(pd.read_csv(path))==count
    seals=[(controlled.CONF,controlled.manifest()),(shear.SEAL,shear.files()),(deformation.SEAL,deformation.manifest())]
    for seal,hashes in seals:assert json.loads(seal.read_text())['files']==hashes
    for seed in [71301,78221,22207]:
        suf='' if seed==71301 else f'_{seed}'
        for cohort in ['confirm','confirm_shift']:
            v=pd.read_csv(OUT/f'controlled_{cohort}{suf}.csv.gz')
            assert len(v)==40*14*2*2*7
            assert v.track.nunique()==40 and np.isfinite(v.mse).all()
            assert np.allclose(v.mse,v.irreducible+v.excess,rtol=2e-10,atol=1e-15)
    for key,num in [('shear',11),('deformation',8)]:
        v=pd.read_csv(OUT/f'{key}_confirm.csv.gz')
        assert len(v)==24*num*2*7 and v.track.nunique()==24 and np.isfinite(v.mse).all()
        assert np.allclose(v.mse,v.floor+v.excess,rtol=2e-10,atol=1e-15)
    (OUT/'release_audit.json').write_text(json.dumps(dict(policy_seed_runs=total,windows_per_run=744,
            frames_per_run=14880,matched_frame_windows=True,max_mean_fluct_decomposition_error=max_decomp,
            confirmation_seals_verified=True,independent_prefixes=dict(four_wave_in_range=40,four_wave_faster=40,
            frozen_transfer_shear=24,moving_coordinate_shear=24)),indent=2)+'\n')


def external():
    from . import external as study
    assert json.loads(study.SEAL.read_text())['files']==study.dependencies()
    sources=json.loads((OUT/'external_sources.json').read_text())
    assert len(sources)==6
    for src in sources:
        assert src['bursts']==[0,src['shape'][0]//2]
        assert src['shape'][1]==100 and len(src['slice_sha256'])==4
    windows=pd.read_csv(OUT/'external_windows.csv.gz')
    frames=pd.read_csv(OUT/'external_frames.csv.gz')
    expected={(arm,seed) for arm in study.ARMS for seed in study.SEEDS
              if seed==42 or arm not in ('native','analogsplit','analogdiagonal')}
    assert set(zip(windows.method,windows.seed))==expected
    assert len(windows)==len(expected)*6*2*4 and len(frames)==len(expected)*6*2*80
    keys=['re','burst','method','seed']
    assert not frames.duplicated(keys+['lead']).any()
    assert np.isfinite(windows.select_dtypes('number')).all().all() and np.isfinite(frames.mse).all()
    frames['first']=1+20*((frames.lead-1)//20)
    v=frames.groupby(keys+['first']).mse.mean()
    assert np.allclose(v,windows.set_index(keys+['first']).mse.reindex(v.index),rtol=4e-6)
    assert np.allclose(windows.mse,windows.mean_error+windows.fluct_error,rtol=4e-6)
    first = windows[windows['first'] == 1].set_index(['re', 'burst', 'seed', 'method'])
    plus = first.xs('direction_plus', level='method')
    minus = first.xs('direction_minus', level='method').reindex(plus.index)
    difference = plus - minus
    mean_gap = (difference.mean_error.abs() / minus.mse).max()
    energy_gap = (difference.pred_energy.abs() / minus.pred_energy).max()
    assert len(difference) == 36 and mean_gap < 1e-6 and energy_gap < 1e-6
    first_window = dict(max_mean_error_gap_relative_to_mse=mean_gap,
                        max_relative_fluctuation_energy_gap=energy_gap,
                        average_centered_correlation_difference=difference.phase.mean(),
                        bursts_with_lower_forward_mse=int((difference.groupby(['re', 'burst']).mse.mean() < 0).sum()),
                        burst_seed_pairs_with_lower_forward_mse=int((difference.mse < 0).sum()))
    (OUT/'external_audit.json').write_text(json.dumps(dict(frozen_assets_verified=True,regimes=6,
        bursts_per_regime=2,contiguous_forecast_length=80,policy_seed_runs=len(expected),
        rows_frame=len(frames),rows_window=len(windows),paired_unit='Reynolds condition',
        first_window_sign_comparison=first_window),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['provenance','algebra','files','external'])
    globals()[p.parse_args().action]()
