import json
from pathlib import Path
import tempfile
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from fit_state import load_split
from state_data import file_hash
from modes import ROOT as PARENT
from flow import RAW
from predict_local import LocalForecast
from prepare import CACHE,ROLES
from source_model import ROOT,Source,coefficients
from summarize_local import read

def main():
    assignments=json.loads((ROOT/'folds.json').read_text())
    by_name={r['file']:r['re'] for r in torch.load(CACHE/'fit.pt')['rows']}
    re_groups={}
    for f,fold in assignments.items():
        re_groups.setdefault(by_name[f],set()).add(fold)
    assert all(len(f)==1 for f in re_groups.values())
    for fold in [0,1,2]:
        expected={f for f,k in assignments.items() if k!=fold}
        for arm in ('point','local'):
            ck=torch.load(ROOT/f'{arm}_{fold}_42.pt')
            assert set(ck['training_files'])==expected
    frames=read('frames');windows=read('windows')
    keys=['split','file','origin','arm','seed','action']
    assert not frames.duplicated(keys+['lead']).any()
    grouped=frames.groupby(keys)
    assert (grouped.lead.nunique()==20).all()
    np.testing.assert_allclose(grouped.mse.mean().sort_index(),windows.set_index(keys).mse.sort_index(),atol=3e-9)
    baseline=frames.query("arm=='oracle' and action=='direct'")[keys[:3]+['lead','mse']].rename(columns={'mse':'base_mse'})
    df=frames.merge(baseline,on=keys[:3]+['lead'],validate='many_to_one')
    np.testing.assert_allclose(df.base_mse-df.mse,df.alignment-df.energy,atol=7e-10)
    for role in ROLES:
        expected=len(torch.load(CACHE/(role+'.pt'))['rows'])
        assert len(windows.query("split==@role and arm=='local' and action=='combined'"))==expected*(1 if role=='fit' else 3)
    prev=pd.read_csv(PARENT/'carrier_scores.csv.gz')
    for a,b in [('true_previous','oracle'),('learned_with_true_weights','published')]:
        ours=df.query("arm==@b and action=='carried' and lead>=12 and seed==42 and split in ['source_selection','development','historical']")
        theirs=prev.query("state==@a and policy=='history_speed' and target=='after_direct'")
        merged=ours.merge(theirs,on=['split','file','origin','lead'],validate='one_to_one')
        assert len(merged)==(60+48+48)*9
        np.testing.assert_allclose(merged.alignment_x-merged.energy_x,merged.saved,atol=2e-9,rtol=.0002)
    raw=load_split('source_selection')
    x,y=(raw[k][:4].cuda() for k in ('x','y'))
    net=LocalForecast()
    diffs={}
    for action in ('carried','current','combined'):
        out=net(x,action)
        obs=(out-y).square().mean((1,3,4)).cpu().numpy()
        rr=frames.query("split=='source_selection' and seed==42 and arm=='local' and action==@action")
        ref=np.stack([rr[(rr.file==row['file'])&(rr.origin==row['origin'])].sort_values('lead').mse for row in raw['rows'][:4]])
        np.testing.assert_allclose(obs,ref,atol=3e-9,rtol=.0001)
        diffs[action]=float(np.max(abs(obs-ref)))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        np.save(path/'x.npy',x[0].cpu().numpy())
        subprocess.run([sys.executable,str(ROOT/'predict_local.py'),str(path/'x.npy'),str(path/'out.npy'),'--action','combined'],check=True)
        np.testing.assert_array_equal(np.load(path/'out.npy'),net(x[:1],'combined')[0].cpu().numpy())
    source_set={r['file'] for r in raw['rows']}
    cal=json.loads((ROOT/'calibration_inputs.json').read_text())
    assert len(cal)==10 and source_set.isdisjoint(r['file'] for r in cal)
    assert len(list(RAW.glob('*.h5')))==82
    report=dict(parent_commit='1f92349a22f5b494d8eba25032bd40fc3ca4fb14',frames=len(frames),windows=len(windows),
        frozen_coefficients=list(coefficients()),added_coefficients=list(coefficients(target='after_source')),
        frozen_table_hash=file_hash(PARENT/'carrier_coefficients.csv'),cache_manifest_hash=file_hash(PARENT/'verification.json'),
        inputs={r:file_hash(CACHE/(r+'.pt')) for r in ROLES},models={p.name:file_hash(p) for p in ROOT.glob('*.pt')},
        local_parameters=sum(p.numel() for p in Source('local').parameters()),point_parameters=sum(p.numel() for p in Source('point').parameters()),
        re_folds={str(k):next(iter(f)) for k,f in re_groups.items()},live_cache_max_frame_mse_delta=diffs,
        cli_equal=True,native_calls=1,denoises_per_case=4,local_hdf5_count=82)
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    main()
