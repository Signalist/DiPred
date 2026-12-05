import json,time
import numpy as np
import torch
from local_credit_model import HERE,tiles,perpendicular,features
from issue_credit import LocalIssue
from history_issue import HistoryLocalIssue
from dataset_v5 import iterdata
from fit_state import device

def measure(fn):
    for _ in range(3):fn()
    tt=[]
    for _ in range(15):
        torch.cuda.synchronize();t=time.perf_counter();fn();torch.cuda.synchronize();tt.append(1000*(time.perf_counter()-t))
    return dict(median_ms=float(np.median(tt)),p90_ms=float(np.percentile(tt,90)))
@torch.inference_mode()
def run():
    raw,_=next(iter(iterdata('source_selection')));x,b,v=(raw[k][:1].cuda() for k in ('x','b','v'))
    n=LocalIssue(kinds=['native1']);h=HistoryLocalIssue(kinds=['extra1']);n(x,b,v)
    base,d=n.library(x,b,v);p=perpendicular(tiles(d,'local'));f=features(x,base,p)
    items={'native1_issued_x_b_v':lambda:n(x,b,v),'center_and_complete_bank':lambda:n.library(x,b,v),'local_geometry_and_features':lambda:features(x,base,perpendicular(tiles(d,'local'))),'increment_readout_only':lambda:n.from_local(base,p,f),'extra_history_only_from_x':lambda:h(x)}
    o={k:measure(fn) for k,fn in items.items()}
    (HERE/'cost.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(0),batch=1,repeats=15,overlap='shared A100, excludes initial frozen DiPred issue and direct head activation',times=o),indent=2)+'\n')
if __name__=='__main__':device();torch.set_num_threads(1);run()
