"""Evaluate frozen readouts on complete physical 20-frame forecasts."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from local_credit_model import HERE,Coeff,LIB,file_hash
from prepare_credit import ROLES,DEV,CACHE
from train_credit import dataset
from issue_credit import LocalIssue
from fit_state import device
from static_credit import forecast
BASE=[('native1','raw',42),('native1','power',42),('native1','signed',42),('extra1','raw',42),('extra1','power',42),('extra1','signed',42),('native4','raw',42),('native4','power',42),('native4','signed',42),('extra4','signed',42),('history4','signed',42),('space1','signed',42),('time1','signed',42)]

def heads(arms):
    ans=LocalIssue(kinds=(),modes=(),seeds=())
    for k,m,s in arms:
        cp=HERE/f'{k}_{m}_{s}.pt';n=Coeff(m).cuda().eval()
        n.load_state_dict(torch.load(cp,map_location='cuda')['weights']);ans.heads[(k,m,s)]=n
    return ans

@torch.inference_mode()
def score(role,suite):
    cache=json.loads((HERE/f'{role}_cache.json').read_text());directory=CACHE/cache['cache_name']
    ds=dataset(role);f,g,a,e=ds['tensors'];rows=[];oracle=[];off=0
    for z in sorted(directory.glob('[0-9][0-9][0-9][0-9].pt')):
        blob=torch.load(z);base,p,y=[blob[k].cuda() for k in ('b','p','y')];n=len(y)
        preds,coeff=suite.from_local(base,p,f[off:off+n].cuda())
        preds.update(forecast(base,p,json.loads((HERE/'static_source_weights.json').read_text())))
        for key,pred in preds.items():
            de=pred-y;mean=de.mean(2,True);delta=pred-base;lead=de.square().mean((1,3,4))
            vals=torch.stack([lead.mean(1),lead[:,0],lead[:,:5].mean(1),lead[:,-5:].mean(1),mean.square().flatten(1).mean(1),(de-mean).square().flatten(1).mean(1),de.diff(dim=2).square().flatten(1).mean(1),(de[:,:,4:]-de[:,:,:-4]).square().flatten(1).mean(1),delta.square().flatten(1).mean(1),(delta*(y-base)).flatten(1).mean(1)],1).cpu().numpy()
            for j,r in enumerate(blob['rows']):rows.append(dict(**r,role=role,arm=key,**dict(zip(['mse','first','early','late','mean_field','dynamic','lag1','lag4','energy','dot'],vals[j])),**dict(zip([f't{i:02}' for i in range(1,21)],lead[j].cpu().numpy()))))
        for key,co in coeff.items():
            kind=key.split('_')[0]
            if len(LIB[kind])!=1:continue
            idx=LIB[kind][0]
            gg=g[off:off+n,:,idx,idx].numpy();aa=a[off:off+n,:,idx].numpy();cc=co.squeeze(2).cpu().numpy()
            opt=(aa/np.maximum(gg,1e-20)).clip(-1,1)
            for j,r in enumerate(blob['rows']):
                window=(dict(**r,role=role,arm=key))
                weight=gg[j]
                for block in range(128):
                    oracle.append(dict(window,block=block,group= r['group'],dot=aa[j,block],energy=weight[block],predicted=cc[j,block],bounded_oracle=opt[j,block]))
        off+=n
    assert off==len(ds['meta'])
    d=pd.DataFrame(rows);d.to_csv(HERE/f'{role}_predictions.csv.gz',index=False)
    pd.DataFrame(oracle).to_csv(HERE/f'{role}_coefficient_audit.csv.gz',index=False)
    cols=['mse','dynamic','mean_field','lag1','lag4','first','early','late','dot','energy']
    v=d.groupby(['domain','file','arm'])[cols].mean();v.to_csv(HERE/f'{role}_file.csv.gz');v.groupby(['domain','arm']).mean().to_csv(HERE/f'{role}_physical.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+',choices=ROLES[2:]+DEV);p.add_argument('--extra',nargs='*',default=[]);p.add_argument('--freeze',action='store_true');o=p.parse_args()
    extra=[(k,m,int(s)) for k,m,s in [v.split(':') for v in o.extra]];arms=BASE+extra
    names=[f'{k}_{m}_{s}.pt' for k,m,s in arms]+['PROTOCOL.md','local_credit_model.py','issue_credit.py','train_credit.py','prepare_credit.py','static_credit.py','static_source_weights.json','score_credit.py']
    digest={name:file_hash(HERE/name) for name in names};p=HERE/'credit_freeze.json'
    if o.freeze:
        assert all(r in ROLES[2:] for r in o.roles);p.write_text(json.dumps(digest,indent=2)+'\n')
    else:assert digest==json.loads(p.read_text())
    device();torch.set_num_threads(1);suite=heads(arms)
    for r in o.roles:score(r,suite)
