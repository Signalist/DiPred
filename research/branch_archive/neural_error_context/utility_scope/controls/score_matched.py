import argparse
import json
import numpy as np
import pandas as pd
import torch
from issue_matched import MatchedAffineIssue
from score_controls import parts
from seven_bank import HERE
from fit_state import device
from state_data import file_hash
ROLES=('source_selection','sim_validation','confirmation','replication')

@torch.inference_mode()
def score(role):
    rows=[]
    models={steps:MatchedAffineIssue(steps) for steps in (1200,2400)}
    for x,b,y,meta in parts(role):
        for budget,m in models.items():
            pred=m.from_fields(x,b)
            e=pred-y
            leads=e.square().mean((1,3,4))
            m=e.mean(2,True)
            st=torch.stack([leads.mean(1),e.sub(m).square().flatten(1).mean(1),e.diff(dim=2).square().flatten(1).mean(1),(e[:,:,4:]-e[:,:,:-4]).square().flatten(1).mean(1),e.mean(2).square().flatten(1).mean(1)],1).cpu().numpy()
            for i,r in enumerate(meta):
                rows.append(dict(**r,role=role,arm=f'affine_matched_{budget}',**dict(zip(('mse','dynamic','lag1','lag4','mean_field'),st[i])),**dict(zip([f't{k:02}' for k in range(1,21)],leads[i].cpu().numpy()))))
    d=pd.DataFrame(rows)
    d.to_csv(HERE/f'matched_{role}_windows.csv.gz',index=False)
    cols=['mse','dynamic','lag1','lag4','mean_field']
    d.groupby(['domain','file','arm'])[cols].mean().groupby(['domain','arm']).mean().to_csv(HERE/f'matched_{role}_absolute.csv')
    print(role,len(rows),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('roles',nargs='+',choices=ROLES);a.add_argument('--freeze',action='store_true');o=a.parse_args()
    names=['affine_matched_42_1200.pt','affine_matched_42_2400.pt','issue_matched.py','matched_affine.py','matched_scales.json','score_matched.py','MATCHED_SCALE.md','all_control_lock.json']
    receipt={f:file_hash(HERE/f) for f in names}
    f=HERE/'matched_lock.json'
    if o.freeze:
        assert all(r in ROLES[:2] for r in o.roles);f.write_text(json.dumps(receipt,indent=2)+'\n')
    else:assert json.loads(f.read_text())==receipt
    device();torch.set_num_threads(1)
    for r in o.roles:score(r)
