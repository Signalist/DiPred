"""Re-issue the independent combined API on real held-out windows and verify archived MSE."""
import json
import time
import pandas as pd
import numpy as np
import torch
from seven_bank import HERE
from dataset_v5 import iterdata
from deployed import AllControls
from fit_state import device
from state_data import file_hash

def verify():
    device();torch.set_num_threads(1);torch.set_grad_enabled(False)
    suite=AllControls()
    raw,rows=next(iter(iterdata('source_selection')))
    x,b,v,y=[raw[k][:1].cuda() for k in ('x','b','v','y')]
    r=rows[0];result=suite(x,b,v);fs=suite.bank(x,b,v)
    archive=pd.read_csv(HERE/'source_selection_raw.csv.gz')
    matched=pd.read_csv(HERE/'matched_source_selection_windows.csv.gz').rename(columns={'arm':'method'})
    d=pd.concat([archive,matched],ignore_index=True)
    d=d[(d.file==r['file'])&(d.origin==r['origin'])].set_index('method')
    worst=0.
    for name,p in result.items():
        key=name if name in d.index else name+'_42'
        diff=abs((p-y).square().mean().item()-d.loc[key,'mse'])
        assert diff<1e-8,(name,diff);worst=max(worst,diff)
    for _ in range(5):suite.affine.from_fields(x,fs)
    times=[]
    for _ in range(30):
        torch.cuda.synchronize();t=time.perf_counter();suite.affine.from_fields(x,fs);torch.cuda.synchronize();times.append(1000*(time.perf_counter()-t))
    obj=dict(file=r['file'],origin=r['origin'],methods=list(result.keys()),max_absolute_error=worst,affine_head_with_stack_batch1_median_ms=float(np.median(times)),affine_head_p90_ms=float(np.percentile(times,90)),manifest={f:file_hash(HERE/f) for f in ('deployed.py','all_control_lock.json','matched_lock.json')})
    (HERE/'deployed_smoke.json').write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':verify()
