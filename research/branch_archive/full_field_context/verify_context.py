import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load, legal, threshold
from context_net import ROOT, saved
from fit_state import WEIGHTS, load_split
from state_data import OUT, CHECKPOINT, file_hash
from verify_error import duration
from train_error import restored
from predict_context import Forecast

def main():
    f=pd.read_csv(ROOT/'frames.csv.gz')
    w=pd.read_csv(ROOT/'windows.csv.gz')
    keys=['split','file','origin','task','arm','seed']
    group=f.groupby(keys)
    assert group.size().eq(20).all() and group.lead.nunique().eq(20).all()
    np.testing.assert_allclose(f.base-f.mse,2*f['dot']-f.power,atol=2e-9)
    np.testing.assert_allclose(group.mse.mean().reindex(w.set_index(keys).index),w.mse,atol=1e-9)
    raw=load_split('source_selection')
    cached=load('source_selection')
    x,y,b=(raw[k][:4].cuda() for k in ['x','y','b'])
    v,e,z=(cached[k][:4].cuda() for k in ['base','e','z'])
    torch.testing.assert_close(y-v,e)
    torch.testing.assert_close(legal(x,b,v),z)
    torch.testing.assert_close(y-b,e+.02*z[:,82:].reshape_as(e))
    proof={}
    with torch.inference_mode():
        for arm in ['native','strong','L','Lwide','G']:
            net=Forecast(arm)
            expected=b if arm=='native' else v if arm=='strong' else v+net.model(z)
            err=(expected-net.issue(x)).abs().max().item()
            assert err<2e-5
            proof[arm]=dict(max_velocity_diff=err,median_ms=duration(lambda:net.issue(x[:1])),head_params=0 if net.model is None else sum(p.numel() for p in net.model.parameters()))
        old=restored('wide',42)(z,threshold())[0]
        delta=(old-saved('mean','L',42)(z)).abs().max().item()
        assert delta < 2e-6
        # Separately trained copies can diverge slightly under CUDA kernels.
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'x.npy'
            target=Path(tmp)/'p.npy'
            np.save(data,x[0].cpu().numpy())
            subprocess.run([sys.executable,str(ROOT/'predict_context.py'),str(data),str(target),'--arm','Lwide'],check=True)
            np.testing.assert_array_equal(np.load(target),Forecast('Lwide').issue(x[:1])[0].cpu().numpy())
    receipt=json.loads((OUT/'cache.json').read_text())
    proof.update(parent_wide_max_velocity_delta=delta,cli_exact=True,gpu=torch.cuda.get_device_name(),
                 input_manifest_sha256=file_hash(ROOT.parent/'reference_error_states'/'inputs.json'),
                 backbone=file_hash(CHECKPOINT),direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),
                 simple=file_hash(WEIGHTS/'simple_fit_42_best.pt'),normalization=file_hash(WEIGHTS/'normalization.pt'),
                 sampler=receipt['sampler'],weights={p.name:file_hash(p) for p in ROOT.glob('*.pt')})
    files=[set(x.file) for _,x in w.groupby('split')]
    assert len(set.union(*files))==sum(map(len,files))
    assert '26700_10.h5' in set(w.query("split=='development'").file)
    (ROOT/'verification.json').write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    main()
    print('Checked forecast replay, CLI, physical MSE identities, all leads, partitions and weight hashes.')
