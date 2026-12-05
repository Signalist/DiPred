"""Independently issue the 2,400-update field and raw-action/convex ablations on old data."""
import json
import sys
import torch
import pandas as pd
from seven_bank import HERE,V5
from score_controls import parts
from state_data import file_hash
from fit_state import device
DYNAMICS=HERE.parent/'dynamics'
sys.path.insert(0,str(DYNAMICS))
from scope_issue import restore
from network import representation,issue

@torch.inference_mode()
def evaluate():
    which=('field','raw_action','blend')
    receipt={f'{a}_42_2400.pt':file_hash(DYNAMICS/f'{a}_42_2400.pt') for a in which}
    (HERE/'field_budget_review_identity.json').write_text(json.dumps(receipt,indent=2)+'\n')
    models={a:restore(a,42,2400) for a in which}
    for role in ('confirmation','replication'):
        rows=[]
        for x,bank,y,meta in parts(role):
            modes={mode:representation(x,bank,mode) for mode in ('full','raw_action')}
            for a,net in models.items():
                f,p,t=modes[a if a=='raw_action' else 'full']
                out=issue(net,f,p,t);e=out-y
                m=e.mean(2,True)
                vals=torch.stack([e.square().flatten(1).mean(1),(e-m).square().flatten(1).mean(1),e.diff(dim=2).square().flatten(1).mean(1),(e[:,:,4:]-e[:,:,:-4]).square().flatten(1).mean(1),m.square().flatten(1).mean(1)],1).cpu().numpy()
                for r,val in zip(meta,vals):rows.append(dict(**r,role=role,method=a+'_budget2400',**dict(zip(('mse','dynamic','lag1','lag4','mean_field'),val))))
        pd.DataFrame(rows).to_csv(HERE/f'field_budget_{role}_windows.csv.gz',index=False)
        print(role,len(rows),flush=True)
if __name__=='__main__':device();torch.set_num_threads(1);evaluate()
