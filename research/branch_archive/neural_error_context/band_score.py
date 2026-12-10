"""Independent scoring for the post-field operator and all same-input controls."""
import argparse
import json
import torch
import pandas as pd
from band_train import (ROOT,iterdata,analyse,deploy,BandHead,device,Reference,SpectralHistory,
                        prior_fields,frozen,file_hash)
from physical_metrics import rows

@torch.inference_mode()
def run(role,check):
    device();hist=SpectralHistory();qref=Reference();base=frozen()
    if role in ('confirmation','replication') and check is None:raise RuntimeError('independent field scoring requires a prespecified weight manifest')
    if check:
        k=json.loads((ROOT/check).read_text())
        for p,h in k['files'].items():assert file_hash(ROOT/p)==h,p
        arms=k['heads']
    else:arms=[('signed',42),('blend',42),('band',42),('square',42),('no_q',42)]
    nets={}
    for arm,seed in arms:
        n=BandHead(arm).cuda().eval();n.load_state_dict(torch.load(ROOT/f'band_{arm}_{seed}.pt')['weights']);nets[arm,seed]=n
    output=[]
    for raw,meta in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')];q=qref(x,b,v)
        h,e=prior_fields(hist.hist,x);s=hist.from_prior(x,h,e);a=base(x,q,h,e,s)
        fields=dict(frozen_field=a,BIV=q,spectral_history=s)
        for hide in sorted(set(z[0]=='no_q' for z in nets)):
            by,c=analyse(x,q,s,a,hide)
            for (arm,seed),net in nets.items():
                if (arm=='no_q')==hide:fields[f'band_{arm}_{seed}']=deploy(net,by,c,a)
        for name,pred in fields.items():output.extend(rows(meta,name,pred,y,a))
    d=pd.DataFrame(output);d.to_csv(ROOT/f'band_{role}_leads.csv.gz',index=False)
    d.groupby(['domain','file','arm'])[['mse','dynamic','lag1','lag4','dot','energy']].mean().groupby(['domain','arm']).mean().to_csv(ROOT/f'band_{role}_scores.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role');p.add_argument('--check');a=p.parse_args();run(a.role,a.check)
