"""Release checks: physical MSE ledger, output provenance, and target-free replay."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from fit_state import WEIGHTS,load_split
from state_data import OUT,CACHE as INPUT_CACHE,UNIT,file_hash
from prepare import CACHE,ROLES
from modes import ROOT,Readout
from driven import Driven
from predict_wake import Predictor
from flow import CHECKPOINT

def main():
    receipt=json.loads((OUT/'cache.json').read_text())
    assert receipt['files']['current.pt']==file_hash(CHECKPOINT)
    identities={r:file_hash(INPUT_CACHE/(r+'.pt')) for r in ROLES}
    assert identities=={r:receipt['splits'][r]['cache'] for r in ROLES}
    costs={}
    packet=torch.load(CACHE/'source_selection.pt')
    raw=load_split('source_selection')
    x,y=raw['x'][:4].cuda(),raw['y'][:4].cuda()
    seeds=[42,7,109]
    native_files=ROOT/'history_full_42_frames.csv.gz'
    arms=dict(native='native',simple='simple',direct='direct',history='history_full',forecast='native_full',
              pixel='pixel_full',transport='driven_transport',mix='driven_mix')
    for key,tag in arms.items():
        ref=pd.read_csv(native_files if key in ('native','simple','direct') else ROOT/f'{tag}_42_frames.csv.gz')
        ref=ref[(ref['split']=='source_selection')&(ref.arm==tag)].set_index(['file','origin','lead'])
        engine=Predictor(key,42)
        live=engine(x)
        values=(live-y).square().mean((1,3,4)).cpu().numpy()
        max_error=0
        for row,v in zip(packet['rows'][:4],values):
            same=ref.loc[(row['file'],row['origin'])].sort_index().mse.to_numpy()
            np.testing.assert_allclose(same,v,atol=3e-9,rtol=.0001)
            max_error=max(max_error,float(np.abs(same-v).max()))
        times=[]
        for j in range(10):
            torch.cuda.synchronize()
            start=time.monotonic()
            engine(x[:1])
            torch.cuda.synchronize()
            if j>=3:
                times.append((time.monotonic()-start)*1000)
        costs[key]=dict(batch_one_ms=float(np.median(times)),max_lead_mse_difference=max_error)
    with tempfile.TemporaryDirectory() as td:
        prefix=Path(td)/'x.npy'
        dest=Path(td)/'forecast.npy'
        np.save(prefix,x[0].cpu().numpy())
        subprocess.run([sys.executable,str(ROOT/'predict_wake.py'),str(prefix),str(dest),'--arm','transport'],check=True)
        np.testing.assert_array_equal(np.load(dest),Predictor('transport')(x[:1])[0].cpu().numpy())
    win=pd.concat([pd.read_csv(p) for p in ROOT.glob('*_windows.csv.gz')])
    leads=pd.concat([pd.read_csv(p) for p in ROOT.glob('*_frames.csv.gz')])
    k=['split','file','origin','arm','seed']
    assert not leads.duplicated(k+['lead']).any()
    grouped=leads.groupby(k)
    assert (grouped.lead.nunique()==20).all()
    np.testing.assert_allclose(grouped.mse.mean().sort_index(),win.set_index(k).mse.sort_index(),atol=3e-9)
    direct=win[win.arm=='direct'][k[:3]+['mse']].rename(columns={'mse':'base_mse'})
    wide=win.merge(direct,on=k[:3],validate='many_to_one')
    np.testing.assert_allclose(wide.base_mse-wide.mse,wide.alignment-wide.delta_power,atol=5e-10)
    for arm in ['history_full','native_full','pixel_full','driven_transport','driven_mix']:
        assert set(win[win.arm==arm].seed)==set(seeds)
        for role in ROLES[1:]:
            n=len(receipt['splits'][role]['rows'])
            assert len(win[(win.arm==arm)&(win.split==role)])==n*3
    offline_calls={}
    for role in ROLES[1:]:
        r=pd.read_csv(ROOT/f'reissue_{role}.csv.gz')
        for scale,total in [('inc','inc_mse'),('cumulative','mse')]:
            columns=[c for c in r.columns if c.endswith(scale+'_credit')]
            np.testing.assert_allclose(r[columns].sum(axis=1),r[total],atol=8e-10,rtol=1e-5)
        n=len(receipt['splits'][role]['rows'])
        assert len(r)==n*20*3
        offline_calls[role]=4*n*(1+19*4)
        for name in ('mse','reduction'):
            w,h=Image.open(ROOT/f'{role}_{name}.png').size
            assert w*2==h*5
    files={str(p.relative_to(ROOT)):file_hash(p) for p in sorted(ROOT.rglob('*')) if p.is_file()
           and p.suffix in ('.pt','.gz','.csv','.txt','.png','.py')}
    record=dict(native_hash=file_hash(CHECKPOINT),sampler=receipt['sampler'],normalization=receipt['normalization'],
                manifests=file_hash(OUT/'cache.json'),weights={k:file_hash(WEIGHTS/k) for k in
                    ['simple_fit_42_best.pt','direct_long_42_best.pt','normalization.pt']},
                inputs=identities,splits={r:receipt['splits'][r]['split'] for r in ROLES},
                intermediate_cache={r:file_hash(CACHE/(r+'.pt')) for r in ROLES},
                base_commit='0bb5c7a0dac2636c84117dbc3a8659c407a1763b',
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),costs=costs,
                readout_parameters=sum(p.numel() for p in Readout().parameters()),
                incremental_gate_parameters=sum(p.numel() for p in Driven().parameters()),
                offline_denoises=offline_calls,online_denoises_per_window=4,
                frame_rows=len(leads),window_rows=len(win),cli_exact=True,artifacts=files)
    (ROOT/'verification.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    main()
