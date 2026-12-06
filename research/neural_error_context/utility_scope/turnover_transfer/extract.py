"""Extract features and privileged MSE moments from versioned already-issued fields."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
REV=SCOPE/'reverse_observer'
for folder in (REV,SCOPE,SCOPE/'reverse_review'):
    sys.path.insert(0,str(folder))
from issued import bundle, Library, source_id
from spatial_cycle import SpatialRepair, residual_image, center_net, hist_fields
from train_repair import load_reverse
from observer_field import prepared
from reverse_review.mix import ReverseMix, dirs, untile
from fit_state import device
from state_data import file_hash
from features import CURRENT,TIME,PAIR_FEATURES,persistence,turnover,directional,power,shuffled_order

TRAIN=('fit','sim_fit','train')
VALID=('source_selection','sim_validation','valid')
FACILITY=('ntnu','meshgraphnets')
CONTRASTS=('band','spatial_refit','spatial_replace')

def no_time_mean(x):
    return x-x.mean(2,keepdim=True)

class IssuedHeads:
    def __init__(self):
        self.reverse=load_reverse('expanded')
        self.net={arm:SpatialRepair(arm).cuda().eval() for arm in ('signed','history')}
        for arm,m in self.net.items():
            obj=torch.load(REV/f'spatial_{arm}_42_1200.pt',map_location='cpu')
            m.load_state_dict(obj['weights'])
        self.affine={a:center_net(a) for a in self.net}
        self.ordinary=ReverseMix('expanded','logit')

    def from_fields(self,x,z):
        ref=residual_image(x,z,self.reverse,'signed')
        zh=hist_fields(z)
        history_img=residual_image(x,zh,self.reverse,'signed')
        sp=self.net['signed'](x,z,ref,self.affine['signed'](x,z))
        h=self.net['history'](x,z,history_img,self.affine['history'](x,z))
        c=self.net['signed'](x,zh,history_img,self.affine['signed'](x,zh))
        return [(z[:,:,5],z[:,:,2]),(sp,h),(sp,c)]

def build_records(x,z,y,rows,heads):
    var,per=persistence(x)
    t=turnover(x)
    s=turnover(shuffled_order(x))
    assert torch.isfinite(t).all() and torch.isfinite(s).all()
    pairs=heads.from_fields(x,z)
    f,_,base=prepared(x,z,heads.reverse,'signed')
    coeff=heads.ordinary.coeff(f)
    ordinary=base+untile((coeff[...,None]*dirs(z)).sum(-2))
    controls=[z[:,:,0],z[:,:,1],ordinary]
    ctl_names=('fforma6','empirical','ordinary_logit')
    ctl_mse=torch.stack([power(u-y) for u in controls],1)
    signed_features=f[...,40:].flatten(1,3)
    idx=[0,1,2,7,8,9,14,15,16,17,18,20]
    signed_features=signed_features[:,:,idx]
    errors=torch.cat([signed_features.mean(1),signed_features.std(1,unbiased=False)],1)
    names=CURRENT+TIME+[f'shuffled_{f}' for f in TIME]+list(ctl_names)+[f'backcast_{j}' for j in range(24)]
    base=torch.cat((per,t,s,ctl_mse,errors),1).cpu().numpy()
    all_rows=[]
    for pair,(n,h) in zip(CONTRASTS,pairs):
        d=n-h
        e=y-h
        ed=no_time_mean(e)
        dd=no_time_mean(d)
        align=(e*d).flatten(1).mean(1)
        en=power(d)
        hm=power(e)
        nm=power(n-y)
        da=(ed*dd).flatten(1).mean(1)
        de=power(dd)
        dh=power(ed)
        dn=power(no_time_mean(n-y))
        check=2*align-en
        assert torch.allclose(hm-nm,check,rtol=1e-4,atol=1e-6)
        first=power((n-y)[:,:,:5])
        first_h=power(e[:,:,:5])
        last=power((n-y)[:,:,-5:])
        last_h=power(e[:,:,-5:])
        a=directional(x,d,h,var)
        more=torch.stack([var,en,align,check,hm,nm,da,de,dh,dn,first_h,first,last_h,last],1)
        cols=names+PAIR_FEATURES+['variance','energy','alignment','utility','history','native_direction','dynamic_alignment','dynamic_energy','history_dynamic','native_dynamic','history_first5','native_first5','history_last5','native_last5']
        table=pd.DataFrame(np.column_stack([base,a.cpu().numpy(),more.cpu().numpy()]),columns=cols)
        all_rows.append(pd.concat([pd.DataFrame(rows).assign(contrast=pair),table],axis=1))
    return all_rows

def cache_source(role):
    p=REV/f'{role}_identity.json'
    record=json.loads(p.read_text())
    if record['payload']!=source_id(role):raise RuntimeError(f'Identity mismatch {role}')
    return record['sha'],file_hash(p)

def source(role):
    p=bundle(role);x,z,y=p['data'];rows=p['rows']
    for k in range(0,len(x),8):
        idx=slice(k,k+8)
        yield x[idx].cuda(),z[idx].cuda(),y[idx].cuda(),rows[idx]

def facility(role):
    from cohorts.ntnu.new_panel import iteration, verified
    lib=Library()
    verified(role)
    for raw,target,rows in iteration(role):
        x,b,v=[raw[k].cuda() for k in ('x','b','v')]
        yield x,lib(x,b,v),target.cuda(),rows

@torch.no_grad()
def run(roles):
    torch.set_num_threads(2)
    device()
    identities={}
    heads=IssuedHeads()
    for role in roles:
        rcv=source(role) if role in TRAIN+VALID else facility(role)
        rec=[]
        if role in TRAIN+VALID:identities[role]=cache_source(role)
        else:identities[role]=file_hash(SCOPE/'cohorts/ntnu'/f'{role}_cache.json')
        for x,z,y,r in rcv:
            rec.extend(build_records(x,z,y,[dict(m,role=role) for m in r],heads))
        df=pd.concat(rec,ignore_index=True)
        for k,v in [('rate',1),('member',0),('dt',float('nan'))]:
            if k not in df:df[k]=v
            elif k!='dt':df[k]=df[k].fillna(v)
        key=['role','domain','file','member','origin','rate','contrast']
        assert not df.duplicated(key).any()
        df.to_csv(HERE/f'{role}_windows.csv.gz',index=False)
        print(role,len(df)//len(CONTRASTS),flush=True)
    mode='source' if set(roles)<=set(TRAIN+VALID) else 'facility'
    files=[REV/'issued.py',REV/'reverse_expanded.pt',REV/'spatial_signed_42_1200.pt',REV/'spatial_history_42_1200.pt',
           REV/'expanded_affine_42_1200.pt',REV/'expanded_hist_affine_42_1200.pt',SCOPE/'reverse_review/expanded_logit.pt',
           Path(__file__),HERE/'features.py']
    (HERE/f'{mode}_extract_identity.json').write_text(json.dumps({'roles':identities,'files':{p.name:file_hash(p) for p in files}},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roles',nargs='+',choices=TRAIN+VALID+FACILITY)
    a=p.parse_args();run(a.roles)

