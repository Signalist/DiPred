import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from fit_state import WEIGHTS,load_split
from state_data import OUT,CHECKPOINT,file_hash
from common import ROOT,ROLES,load,states,threshold,first_positive
from predict_error import Forecast
from train_error import restored
from wave_model import ROOT as WAVE

def duration(fn):
    for _ in range(4):fn()
    torch.cuda.synchronize()
    costs=[]
    for _ in range(30):
        begin=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        costs.append(1000*(time.perf_counter()-begin))
    return float(np.median(costs))

@torch.inference_mode()
def main():
    f=pd.read_csv(ROOT/'frames.csv.gz')
    w=pd.read_csv(ROOT/'windows.csv.gz')
    keys=['split','file','origin','arm','seed']
    group=f.groupby(keys)
    assert (group.lead.nunique()==20).all() and (group.size()==20).all()
    np.testing.assert_allclose(f.base-f.mse,f.alignment-f.power,atol=7e-10)
    np.testing.assert_allclose(group.mse.mean().reindex(w.set_index(keys).index),w.mse,atol=7e-10)
    comp=pd.read_csv(ROOT/'complement.csv.gz')
    assert (comp.groupby(keys[:-1]).lead.nunique()==12).all()
    np.testing.assert_allclose(comp.mse_v-comp.mse_w,comp.net,atol=8e-10)
    prior=torch.load(ROOT/'train_priors.pt')
    for name in ['clock','prior']:
        np.testing.assert_allclose(prior[name].sum(-1).numpy(),1.,atol=1e-5)
    raw=load_split('source_selection')
    x=raw['x'][:4].cuda()
    y=raw['y'][:4].cuda()
    proof={}
    for arm in ['direct','mt','mix_zero','mix_ce','mix_cond']:
        net=Forecast(arm)
        pred=net.issue(x)
        measured=(pred-y).square().mean((1,3,4)).cpu().numpy()
        ref=f.query("split=='source_selection' and arm==@arm and seed==42")
        expected=np.stack([ref[(ref.file==r['file'])&(ref.origin==r['origin'])].sort_values('lead').mse for r in raw['rows'][:4]])
        np.testing.assert_allclose(measured,expected,atol=3e-9,rtol=.0002)
        proof[arm]=dict(max_lead_delta=float(abs(measured-expected).max()),params=sum(p.numel() for p in net.model.parameters()),ms=duration(lambda:net.issue(x[:1])))
    proof['strong_ms']=duration(lambda:net.issue(x[:1],baseline=True))
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        np.save(folder/'x.npy',x[0].cpu().numpy())
        subprocess.run([sys.executable,str(ROOT/'predict_error.py'),str(folder/'x.npy'),str(folder/'p.npy'),'--arm','mix_cond'],check=True)
        np.testing.assert_array_equal(np.load(folder/'p.npy'),net.issue(x[:1])[0].cpu().numpy())
    tr=load('source_selection')
    z=tr['z'][:2].cuda()
    tau=threshold()
    for arm in ('mix_zero','mix_ce','mix_cond'):
        model=restored(arm,42)
        d,l,amp=model(z,tau)
        assert (amp[:,:,:,0]<=-tau).all() and (amp[:,:,:,2]>=tau).all() and (amp[:,:,:,1].abs()<=tau).all()
        torch.testing.assert_close(d,(l.softmax(3)*amp).sum(3))
    # All-neutral and negative episodes remain censored; first positive lead is explicitly supervised.
    fake=tau.new_zeros(1,2,20,1,1)
    fake[:,0,4]=2*tau[:,0,0]
    assert first_positive(states(fake,tau)).flatten().tolist()==[4,20]
    manifest=json.loads((OUT/'cache.json').read_text())
    sets=[{r['file'] for r in m['rows']} for m in manifest['splits'].values()]
    assert sum(map(len,sets))==len(set.union(*sets))
    assert '26700_10.h5' in set(w.query("split=='development'").file)
    proof.update(parent='e8a28b71ab8f966ebc4944bee383920bdd618dfd',backbone=file_hash(CHECKPOINT),
        strong=file_hash(WEIGHTS/'direct_long_42_best.pt'),simple=file_hash(WEIGHTS/'simple_fit_42_best.pt'),normalization=file_hash(WEIGHTS/'normalization.pt'),
        short={a:file_hash(WAVE/f'prefix_{a}_42.pt') for a in ('local','fixed')},sampler=manifest['sampler'],
        cache={r:manifest['splits'][r]['cache'] for r in ROLES},evaluation_frames=len(f),windows=len(w),cli_equal=True,
        model_sha256={p.name:file_hash(p) for p in sorted(ROOT.glob('*.pt'))})
    (ROOT/'verification.json').write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
    print('Physical arrays, censoring, energy identities, mixture, CLI and native replay verified.')
if __name__=='__main__':
    main()
