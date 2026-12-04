import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from fit_state import WEIGHTS,load_split,restored
from predict_signed import Forecast
from signed_model import ROOT,Estimator,features,load_net
from state_data import CHECKPOINT,UNIT,acquire,unpack,file_hash
from modes import observations
from prepare import CACHE
from source_model import ROOT as PREVIOUS

def timing(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(20):
        t=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(1000*(time.perf_counter()-t))
    return float(np.median(samples))

@torch.inference_mode()
def main():
    raw=load_split('source_selection')
    x=raw['x'][:1].cuda()
    y=raw['y'][:1].cuda()
    live=Forecast()
    b,sig,_,calls=acquire(live.native,x)
    assert calls==4
    def direct():
        return b+UNIT*unpack(live.direct((sig-live.stats['mean'])/live.stats['scale'])[0])
    v=direct()
    px=observations(x,b,sig,None,live.native.std)
    d=torch.load(CACHE/'source_selection.pt')
    # Upstream generation used batch four. Independently quantify singleton numerical drift.
    xb=raw['x'][:4].cuda()
    bb,sb,_,_=acquire(live.native,xb)
    vb=bb+UNIT*unpack(live.direct((sb-live.stats['mean'])/live.stats['scale'])[0])
    torch.testing.assert_close(bb.cpu(),d['native'][:4],atol=4e-6,rtol=1e-4)
    torch.testing.assert_close(vb.cpu(),d['direct'][:4],atol=4e-6,rtol=1e-4)
    singleton_diff={'native':(b.cpu()-d['native'][:1]).abs().max().item(),
                    'direct':(v.cpu()-d['direct'][:1]).abs().max().item()}
    fr=pd.read_csv(ROOT/'frames.csv.gz')
    win=pd.read_csv(ROOT/'windows.csv.gz')
    keys=['split','arm','seed','file','origin']
    gp=fr.groupby(keys)
    assert (gp.lead.nunique()==20).all() and (gp.size()==20).all()
    np.testing.assert_allclose(fr.error_power-fr.mse,fr.net,atol=5e-10)
    np.testing.assert_allclose(gp.mse.mean().reindex(win.set_index(keys).index),win.mse,atol=5e-10)
    ref=fr[(fr['split']=='source_selection')&(fr['file']==raw['rows'][0]['file'])&(fr.origin==raw['rows'][0]['origin'])]
    old=pd.read_csv(PREVIOUS/'source_selection_oracle_42_frames.csv.gz')
    old=old.query("action=='direct'").set_index(['file','origin','lead']).sort_index()
    new=fr.query("arm=='direct' and split=='source_selection'").set_index(['file','origin','lead']).sort_index()
    np.testing.assert_allclose(old.mse,new.mse,atol=1e-9)
    timings={'backbone_acquire_ms':timing(lambda:acquire(live.native,x)),
             'direct_extra_ms':timing(direct),'end_to_end_moving_phase_ms':timing(lambda:live(x))}
    diff={}
    counts={}
    count=lambda net:sum(p.numel() for p in net.parameters())
    for arm in ('legacy','joint','fixed_phase','moving_phase','phase_fir','phase_driven','phase_init','envelope'):
        net,scale=load_net(arm,42)
        def branch():
            obs=observations(x,b,sig,None,live.native.std)
            return v+net(features(obs,b,v,arm)/scale)
        timings[arm+'_extra_ms']=timing(branch)
        counts[arm]=count(net)
        pred=branch()
        obs4=observations(xb,bb,sb,None,live.native.std)
        pred4=vb+net(features(obs4,bb,vb,arm)/scale)
        m=(pred4[:1]-y).square().mean((0,1,3,4)).cpu().numpy()
        expect=ref.query("arm==@arm and seed==42").sort_values('lead').mse.to_numpy()
        np.testing.assert_allclose(m,expect,atol=3e-9,rtol=.0002)
        diff[arm]=float(max(abs(m-expect)))
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)
        np.save(path/'x.npy',x[0].cpu().numpy())
        subprocess.run([sys.executable,str(ROOT/'predict_signed.py'),str(path/'x.npy'),str(path/'out.npy')],check=True)
        np.testing.assert_array_equal(np.load(path/'out.npy'),live(x)[0].cpu().numpy())
    hashes={p.name:file_hash(p) for p in ROOT.glob('*.pt')}
    receipt=dict(native_count=count(live.native.net),direct_count=count(live.direct),simple_count=count(restored('simple_fit',42)),
        trainable_count=counts,batch_one_timing_ms=timings,frame_max_abs_diff=diff,native_calls=1,denoises=calls,
        singleton_vs_cache_max_abs=singleton_diff,raw_rows=len(fr),window_rows=len(win),cli_equal=True,models=hashes,backbone=file_hash(CHECKPOINT),
        direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),simple=file_hash(WEIGHTS/'simple_fit_42_best.pt'),
        normalization=file_hash(WEIGHTS/'normalization.pt'),upstream=file_hash(PREVIOUS/'verification.json'),
        input_hashes=json.loads((PREVIOUS/'verification.json').read_text())['inputs'])
    (ROOT/'verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print('Verification passed',len(fr),len(win),flush=True)
if __name__=='__main__':
    main()
