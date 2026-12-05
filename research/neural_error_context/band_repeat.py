"""Secondary seed sensitivity after the initial seed-42 replication was opened."""
import json
import sys
import pandas as pd
from band_score import run,ROOT,file_hash
from report_fields import contrast
from physical_metrics import rows
import torch
from band_train import device,Reference,SpectralHistory,prior_fields,frozen,analyse,BandHead,deploy,iterdata

@torch.inference_mode()
def repeat():
    device();h0=SpectralHistory();q0=Reference();base=frozen();ns={}
    for arm in ('signed','band','square'):
        for seed in (42,7,109):
            m=BandHead(arm).cuda().eval();ck=ROOT/f'band_{arm}_{seed}.pt'
            m.load_state_dict(torch.load(ck)['weights']);ns[arm,seed]=m
    out=[]
    for d,meta in iterdata('replication'):
        x,b,v,y=[d[k].cuda() for k in ('x','b','v','y')];h,e=prior_fields(h0.hist,x);s=h0.from_prior(x,h,e);q=q0(x,b,v);a=base(x,q,h,e,s)
        by,coords=analyse(x,q,s,a,False)
        for (arm,seed),m in ns.items():
            p=deploy(m,by,coords,a)
            out+=rows(meta,f'{arm}_{seed}',p,y,a)
    df=pd.DataFrame(out);df.to_csv(ROOT/'band_seed_sensitivity_leads.csv.gz',index=False)
    vals=[]
    for k,group in df.groupby('domain'):
        t=group.groupby(['file','arm']).mse.mean().unstack()
        for seed in (42,7,109):
            for ref in ('band','square'):
                vals.append(dict(domain=k,seed=seed,reference=ref,**contrast(t[f'signed_{seed}'],t[f'{ref}_{seed}'])))
    pd.DataFrame(vals).to_csv(ROOT/'band_seed_sensitivity.csv',index=False)
if __name__=='__main__':repeat()
