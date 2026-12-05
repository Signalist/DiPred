"""Independent X-only replay, score/budget accounting, and timing of complete pipelines."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
import torch
from common import load
from fit_state import load_split
from state_data import file_hash
from verify_error import duration
from queries import ROOT,query
from issue import Issue
from scoring import empirical_crps
from scales import energies,BANDS
from transport import draw

@torch.inference_mode()
def main():
    info={'parent':'3a26fa7b40dd250e32920b6a90ae5fed27d60062','frozen':json.loads((ROOT.parent/'residual_joint_law'/'verification.json').read_text())}
    for name,value in json.loads((ROOT/'freeze.json').read_text()).items():
        assert file_hash(ROOT/name)==value,name
    bands=[]
    for role in ['source_selection','development','historical']:
        raw=load_split(role)
        d=load(role)
        assert raw['rows']==d['rows']
        x,b,y=[raw[k][:2].cuda() for k in ['x','b','y']]
        v,e,z=[d[k][:2].cuda() for k in ['base','e','z']]
        torch.testing.assert_close(y-v,e)
        torch.testing.assert_close((y-b)-(v-b),e)
        for arm in ['strong','plain','contrast','white','correlated','separable','joint']:
            net=Issue(arm)
            pred=net.predict(x)
            cached=v if arm=='strong' else v+net.regressor(z) if arm in ('plain','contrast') else None
            if cached is None:
                s=net.law.scale(z)
                e0=net.law.sample(s,32,torch.Generator(device='cuda').manual_seed(42))
                cached=v+draw(net.net,z,s,e0,4).mean(0) if arm in ('white','correlated') else v
            diff=(pred-cached).abs().max().item()
            assert diff<3e-5,(arm,diff)
            info.setdefault(arm,{})[role+'_replay_abs']=diff
            if role=='source_selection':
                info[arm]['predict_ms']=duration(lambda:net.predict(x[:1]))
                if arm in ('white','correlated','separable','joint'):
                    info[arm]['sample_ms']={k:duration(lambda:net.sample(x[:1],k,42)) for k in [1,4,8,32,64]}
                if arm=='strong':
                    h=(x[:1]-net.native.mean)/net.native.std
                    info['native_ms']={k:duration(lambda:net.native.net.rollout(h.repeat(k,1,1,1,1),sign=1)*net.native.std+net.native.mean) for k in [1,4,8,32]}
            if arm in ('white','correlated'):
                scores=pd.read_csv(ROOT/f'flow_{role}_queries.csv.gz')
                samples=net.sample(x,64,15004)-v
                observed=empirical_crps(query(samples[:32]),query(e)).cpu().numpy()
                expected=scores.query('arm==@arm and members==32').crps.to_numpy()[:12].reshape(2,6)
                err=np.max(np.abs(observed-expected))
                assert err<2e-5,(arm,role,err)
                info[arm][role+'_max_query_score_delta']=float(err)
                for j in range(0,len(d['rows']),2):
                    sl=slice(j,j+2)
                    z2,e2=d['z'][sl].cuda(),d['e'][sl].cuda()
                    s2=net.law.scale(z2)
                    p=net.law.sample(s2,64,torch.Generator(device='cuda').manual_seed(15004+j))[:32]
                    mean=draw(net.net,z2,s2,p,4).mean(0)
                    for r,seq in zip(d['rows'][sl],energies(e2,mean).cpu().numpy()):
                        for lead,vec in enumerate(seq,1):
                            bands.extend(dict(split=role,**r,arm=arm,lead=lead,band=k,base=ba,power=po,dot=di,net=2*di-po) for k,(ba,po,di) in zip(BANDS,vec))
    with tempfile.TemporaryDirectory() as folder:
        src=Path(folder)/'x.npy'
        dst=Path(folder)/'y.npy'
        np.save(src,x[0].cpu().numpy())
        env={**os.environ,'DIPRED_REFERENCE_CACHE':str(Path(folder)/'absent_reference_cache'),'DIPRED_STATE_CACHE':str(Path(folder)/'absent_state_cache')}
        for mode,arm in [('predict','contrast'),('sample','correlated')]:
            subprocess.run([sys.executable,str(ROOT/'issue.py'),mode,arm,str(src),str(dst),'--members','8'],env=env,check=True)
            net=Issue(arm)
            expected=net.predict(x[:1]) if mode=='predict' else net.sample(x[:1],8,42)
            np.testing.assert_array_equal(expected.cpu().numpy(),np.load(dst))
    info['cli_without_training_cache']=True
    info['model_sha256']={p.name:file_hash(p) for p in sorted(ROOT.glob('*.pt'))}
    (ROOT/'verification.json').write_text(json.dumps(info,indent=2)+'\n')
    pd.DataFrame(bands).to_csv(ROOT/'flow_mean_bands.csv.gz',index=False)
if __name__=='__main__':main()
