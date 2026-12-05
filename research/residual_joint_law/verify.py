import json
from pathlib import Path
import tempfile
import subprocess
import sys
import torch
import pandas as pd
import numpy as np
from common import legal,load
from fit_state import load_split,WEIGHTS
from state_data import file_hash,CHECKPOINT
from context_net import ROOT as CONTEXT
from verify_error import duration
from law import ROOT,Law,patch
from predict_residual_law import Forecast

@torch.inference_mode()
def main():
    raw=load_split('source_selection')
    d=load('source_selection')
    assert raw['rows']==d['rows']
    batch=raw['x'][:4].cuda()
    x=batch[:1]
    v=d['base'][:1].cuda()
    e=d['e'][:1].cuda()
    torch.testing.assert_close(raw['y'][:1].cuda()-v,e)
    info={}
    for arm in ['strong','difference','unrestricted','regional_scalar','independent','separable','joint']:
        net=Forecast(arm)
        out=net.issue(x)
        replay=net.issue(batch)['point'][:1]
        info[arm]={'latency_ms':duration(lambda:net.issue(x))}
        if arm in ('unrestricted','difference'):
            pred=v+net.model(d['z'][:1].cuda())
            torch.testing.assert_close(replay,pred,atol=5e-7,rtol=1e-4)
            info[arm]['singleton_vs_cache_max']=float((out['point']-pred).abs().max())
            info[arm]['trainable']=sum(p.numel() for p in net.model.parameters())
        else:
            torch.testing.assert_close(replay,v,atol=5e-7,rtol=1e-4)
            info[arm]['singleton_vs_cache_max']=float((out['point']-v).abs().max())
        if arm in ('separable','joint','independent'):
            s=out['marginal_std']
            np.testing.assert_allclose(net.law.cy.diag().cpu(),1,atol=2e-5)
            np.testing.assert_allclose(net.law.tx.diag().cpu(),1,atol=2e-5)
            info[arm].update({f'ms_{n}':duration(lambda:net.issue(x,n)) for n in [8,32,128]})
            # Validate analytic projected variance against repeated independent innovations.
            rng=torch.Generator(device='cuda').manual_seed(375)
            t=torch.cat([patch(net.law.sample(s,64,rng)).mean((-1,-2,-3)).flatten() for _ in range(32)])
            ratio=float(t.std()/out['region_std'])
            assert abs(ratio-1)<.075
            info[arm]['mc2048_sd_ratio']=ratio
    native=net.native
    h=(x-native.mean)/native.std
    info['native_stochastic_ms']={n:duration(lambda:native.net.rollout(h.expand(n,-1,-1,-1,-1).contiguous(),sign=1)*native.std+native.mean) for n in [1,4,8,32]}
    with tempfile.TemporaryDirectory() as folder:
        a,b=Path(folder)/'obs.npy',Path(folder)/'out.npz'
        np.save(a,x[0].cpu().numpy())
        subprocess.run([sys.executable,str(ROOT/'predict_residual_law.py'),str(a),str(b),'--arm','joint','--members','8'],check=True)
        expected=net.issue(x,8)
        for k,val in np.load(b).items():np.testing.assert_array_equal(val,expected[k].cpu().numpy())
    df=pd.read_csv(ROOT/'gaussian_windows.csv.gz').query("refit=='all' and arm!='regional_scalar'")
    for col in ['point_mse','pin95','marg_crps','cov90','width90']:
        assert df.groupby(['split','file','origin'])[col].nunique().eq(1).all()
    rawsets=[{r['file'] for r in v['rows']} for v in json.loads((CONTEXT.parent/'reference_error_states'/'inputs.json').read_text()).values()]
    assert len(set.union(*rawsets))==sum(map(len,rawsets))
    info.update(gpu=torch.cuda.get_device_name(),cli_exact=True,backbone=file_hash(CHECKPOINT),direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),simple=file_hash(WEIGHTS/'simple_fit_42_best.pt'),normalization=file_hash(WEIGHTS/'normalization.pt'),scale_head=file_hash(CONTEXT/'risk_Lwide_42.pt'),inputs=file_hash(CONTEXT.parent/'reference_error_states'/'inputs.json'),files={p.name:file_hash(p) for p in ROOT.glob('*.pt')})
    (ROOT/'verification.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
