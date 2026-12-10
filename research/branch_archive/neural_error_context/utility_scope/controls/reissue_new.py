"""Recompute registered field and matched controls, then compare with held-out truth."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from seven_bank import HERE,SevenBank
from fit_state import device
from state_data import file_hash,digest
from history import experts
from issue_matched import MatchedAffineIssue
sys.path.insert(0,str(HERE.parent/'dynamics'))
from scope_issue import restore
from network import representation,issue

@torch.inference_mode()
def run():
    scope=HERE.parent
    cache=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))
    wd=json.loads((scope/'cohorts/well_reservation.json').read_text())['panels']
    dt=[]
    for phase in ('confirmation','replication'):
        for idx,r in enumerate(wd[phase]):
            p=cache/f'well_{phase}'/f'{idx:03d}.pt'
            dt.append((f'well_{phase}',r['file'],r['origins'],p,p.with_suffix('.json')))
    seoul=cache/'seoul/issued.pt'
    dt.append(('seoul','cylinder_wake_velocity_case_D2Q1.mat',json.loads((scope/'cohorts/seoul_reservation.json').read_text())['origins'],seoul,seoul.with_suffix('.json')))
    scores={k:pd.read_csv(scope/f'{k}_point.csv.gz') for k in ['well_confirmation','well_replication','seoul']}
    fields=SevenBank();aff=MatchedAffineIssue(1200);models={a:restore(a,42,1200) for a in ('field','history','power')}
    errors=[]
    for role,fil,origins,pt,meta in dt:
        ident=json.loads(meta.read_text());assert file_hash(pt)==ident['cache_sha']
        raw=torch.load(pt,map_location='cpu')
        assert digest(raw['x'])==ident.get('x_sha',ident.get('x')) and digest(raw['y'])==ident.get('y_sha',ident.get('y'))
        x,b,v=(raw[k].cuda() for k in ('x','b','v'))
        bank=fields(x,b,v);preds={'matched_affine_1200':aff.from_fields(x,bank),'increment_ar':experts(x)[:,:,4],'native':b,'strong':v}
        for mode in ('full','history'):
            f,paths,t=representation(x,bank,mode)
            for name in (('field','power') if mode=='full' else ('history',)):
                preds[name+'_42']=issue(models[name],f,paths,t)
        y=raw['y'].cuda()
        for arm,pred in preds.items():
            ep=(pred-y).square().mean((1,3,4)).cpu().numpy()
            off=scores[role].loc[lambda t:(t.file==fil)&(t.arm==arm)].pivot(index='origin',columns='lead',values='mse').loc[origins].to_numpy()
            assert ep.shape==off.shape
            errors.append(dict(panel=role,file=fil,arm=arm,n_elements=ep.size,max_abs=np.abs(ep-off).max(),mean_abs=np.abs(ep-off).mean()))
    d=pd.DataFrame(errors);d.to_csv(HERE/'new_panel_actual_reissue.csv',index=False)
    assert d.max_abs.max()<4e-7,d.loc[d.max_abs.idxmax()]
if __name__=='__main__':device();torch.set_num_threads(1);run()
