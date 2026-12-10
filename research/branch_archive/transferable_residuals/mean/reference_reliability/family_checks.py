"""Profile joint single-trajectory inference and audit actual rolling-history estimators."""
import json
import time
import tempfile
import subprocess
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from risk_net import HERE,torch
from issue_rel import ReliabilityIssue,from_freeze
from fit_state import device,load_split
@torch.inference_mode()
def main():
    device();x=load_split('source_selection')['x'][:1].cuda();base=ReliabilityIssue();q=base.biv.predict(x);const=torch.ones_like(x)*.047
    names=['base','trend','anchor']+(['phase'] if (HERE/'phase_issuance.json').exists() else [])
    nets={label:from_freeze(family=label) for label in names};pure=from_freeze(42,'hist_clean','trend');clean_err=float((pure(x,q)-pure(x,-q)).abs().max());assert clean_err==0
    shift=x.new_tensor([.07,-.02])[None,:,None,None,None]
    checks={};timings=[]
    funcs={'biv_total':lambda:base.biv.predict(x)}
    for label,n in nets.items():
        a=(n(const,const)-const).abs().max().item();b=(n(x+shift,q+shift)-shift-n(x,q)).abs().max().item()
        assert a<1e-6 and b<1e-6
        checks[label]=dict(parameters=sum(p.numel() for p in n.parameters()),zero_and_constant=a,shift_error=b)
        funcs[label+'_total']=lambda n=n:n(x,base.biv.predict(x));funcs[label+'_post']=lambda n=n:n(x,q)
    rng=np.random.default_rng(413);seed=932
    for k in range(-3,28):
        for label in rng.permutation(list(funcs)):
            torch.cuda.synchronize();ts=time.perf_counter();out=funcs[label]();torch.cuda.synchronize();assert out.isfinite().all()
            if k>=0:timings.append(dict(repetition=k,arm=label,ms=1000*(time.perf_counter()-ts)))
    # Fresh shell exercises CLI bootstrap, physical input contract and complete issue path.
    with tempfile.TemporaryDirectory() as temp:
        a=Path(temp)/'x.npy';b=Path(temp)/'prediction.npy';np.save(a,x.cpu().numpy()[0]);env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('DIPRED_REL_CLI_READY',None)
        subprocess.run([sys.executable,str(HERE/'issue_rel.py'),str(a),str(b)],env=env,check=True)
        v=np.load(b);assert v.shape==tuple(x.shape) and np.isfinite(v).all()
    pd.DataFrame(timings).to_csv(HERE/'family_timing.csv',index=False)
    (HERE/'family_checks.json').write_text(json.dumps(dict(traj=1,denoising=4,shape=list(v.shape),pure_history_q_invariance=clean_err,models=checks),indent=2)+'\n')
if __name__=='__main__':main()
