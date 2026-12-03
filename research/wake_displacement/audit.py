"""Verify input provenance, transform geometry and end-to-end cache replay."""
import json
import time
import numpy as np
import pandas as pd
import torch
from state_data import CACHE,OUT,file_hash,dump
from fit_state import WEIGHTS
from geometry import ROOT,ROLES,baselines,correction,panel,shift,split
from forecast import Forecast
from signals import Head,design,summarize

@torch.no_grad()
def main():
    receipt=json.loads((OUT/'cache.json').read_text())
    assert all(receipt['splits'][r]['cache']==file_hash(CACHE/(r+'.pt')) for r in ROLES)
    models=baselines()
    p=panel('source_selection',models)
    raw=torch.load(CACHE/'source_selection.pt')
    hist=raw['x'][:4].cuda()
    modes={}
    for arm in ('native','simple','direct','gain','shift','add'):
        net=Forecast(arm,42)
        live=net(hist)
        if arm in ('gain','shift','add'):
            x=(design(summarize(p['f'][:4]),'full')-net.scales['mu'])/net.scales['scale']
            reference=p['direct'][:4]+correction(p['field'][:4],net.model(x),arm)
        else:reference=p[{'native':'b','simple':'simple','direct':'direct'}[arm]][:4]
        torch.testing.assert_close(reference,live,rtol=0.,atol=2e-7)
        times=[]
        for j in range(20):
            torch.cuda.synchronize()
            start=time.monotonic()
            net(hist[:1])
            torch.cuda.synchronize()
            if j>=5:times.append((time.monotonic()-start)*1000)
        modes[arm]=dict(live_cache_max=(reference-live).abs().max().item(),batch1_ms=float(np.median(times)))
    field=p['field'][:2]
    q=field.new_zeros(2,20,2,2,2)
    assert correction(field,q,'shift').abs().max()==0
    q[...,0]=.5
    q[...,1]=-.5
    torch.testing.assert_close(correction(field,q,'shift'),shift(field,1,-1)-field,rtol=0.,atol=0.)
    net=Forecast('shift',42)
    live=net(hist[:1],windows=10)
    manual=hist[:1]
    sequence=[]
    for j in range(10):
        manual=net(manual)
        sequence.append(manual)
    torch.testing.assert_close(live,torch.cat(sequence,2),rtol=0.,atol=0.)
    assert live.shape==(1,2,200,32,64)
    sliding=net(hist[:1],windows=1,stride=1)
    manual=hist[:1]
    sequence=[]
    for j in range(20):
        accepted=net(manual)[:,:,:1]
        sequence.append(accepted)
        manual=torch.cat((manual[:,:,1:],accepted),2).contiguous()
    torch.testing.assert_close(sliding,torch.cat(sequence,2),rtol=0.,atol=0.)
    short=pd.read_csv(ROOT/'method/frames.csv.gz')
    assert (short.groupby(['file','split','origin','seed','arm']).lead.nunique()==20).all()
    long=pd.read_csv(ROOT/'rollout200/frames.csv.gz')
    assert (long.groupby(['file','split','origin','seed','arm']).lead.nunique()==200).all()
    roll=json.loads((ROOT/'rollout200/protocol.json').read_text())
    for r,spec in roll.items():
        assert all(n==40*len(spec['rows']) for n in spec['calls'].values())
    stride=pd.read_csv(ROOT/'stride/leads.csv.gz')
    assert len(stride)==39*2*5*200
    assert (stride.groupby(['split','file','arm','stride']).lead.nunique()==200).all()
    fails=pd.read_csv(ROOT/'stride/failures.csv').set_index(['split','file','arm','stride'])
    for key,frame in stride.groupby(['split','file','arm','stride']):
        expected=frame.lead<fails.loc[key,'first_invalid_lead'] if key in fails.index else np.ones(len(frame),bool)
        assert np.array_equal(expected,np.isfinite(frame.mse))
    costs=pd.read_csv(ROOT/'stride/cost.csv')
    for row in costs.itertuples():
        f=fails.reset_index().query('split==@row.split and arm==@row.arm and stride==@row.stride')
        assert int(row.completed)==row.files-len(f)
        expected_calls=row.completed*(200//row.stride)+(np.ceil(f.first_invalid_lead/row.stride)).sum()
        assert row.total_denoises==4*expected_calls
    extra=pd.read_csv(ROOT/'extra_files/frames.csv.gz')
    assert len(extra)==12*2*9*200 and np.isfinite(extra.mse).all()
    windows=pd.read_csv(ROOT/'method/windows.csv.gz')
    keys=['split','file','origin']
    joined=windows.merge(windows.query('arm=="direct"')[keys+['mse']].rename(columns={'mse':'direct_mse'}),on=keys,validate='many_to_one')
    assert np.allclose(joined.direct_mse-joined.mse,joined.alignment-joined.energy,rtol=.002,atol=3e-10)
    dump(ROOT/'verification.json',dict(replay=modes,short_lead_rows=len(short),long_lead_rows=len(long),
        backbone=receipt['files']['current.pt'],sampler=receipt['sampler'],normalization=receipt['normalization'],
        original_direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),ordinary_simple=file_hash(WEIGHTS/'simple_fit_42_best.pt'),
        source_cache_manifest=file_hash(OUT/'cache.json'),split_hashes={r:receipt['splits'][r]['split'] for r in ROLES},
        input_cache={r:receipt['splits'][r]['cache'] for r in ROLES},
        new_parameters=sum(p.numel() for p in net.model.parameters()),cpu_version=torch.__version__,
        gpu=torch.cuda.get_device_name(),geometry_integer_and_zero=True,ten_window_replay=True,
        sliding_window_replay=True,matched_stride_rows=len(stride),nonfinite_rollouts=len(fails),supplementary_rows=len(extra),
        artifacts={str(f.relative_to(ROOT)):file_hash(f) for f in sorted(ROOT.rglob('*')) if f.is_file()
            and f.name!='verification.json' and f.suffix in ('.pt','.csv','.gz','.png','.json','.py','.log')}))
if __name__=='__main__':main()
