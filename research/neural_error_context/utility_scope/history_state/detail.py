"""Outer validation only. Archive temporal diagnostics and fixed-weight sign interventions."""
import json
import numpy as np,pandas as pd
from local_paths import ROOT,device,torch
from hist_field import NAMES
from evidence import bundle
from issue_history import HistoryIssue
from physical_metrics import rows as physical


@torch.inference_mode()
def main():
    device();reg=json.loads((ROOT/'freeze.json').read_text());models={}
    for tag,e in reg['models'].items():models[tag]=HistoryIssue(tag).model
    stats=[];leads=[]
    for role in ('source_selection','sim_validation'):
        d=bundle(role);z=d['inputs'];meta=d['rows']
        for i in range(0,len(meta),6):
            sl=slice(i,i+6);xs=[z[k][sl].cuda() for k in NAMES];y=z['y'][sl].cuda();rec=[dict(role=role,**a) for a in meta[sl]]
            for tag,n in models.items():
                pred,ctr,inc,weight,feat=n(*xs,True)
                leads.extend(physical(rec,tag,pred,y,ctr))
                if tag.startswith('signed'):
                    for policy in ('signed','square','mispair','no_backtest'):
                        n.arm=policy;val=n(*xs);risk=(val-y).square().flatten(1).mean(1)
                        for m,r in zip(rec,risk.cpu().tolist()):stats.append(dict(tag=tag,mode=policy,mse=r,**m))
                    n.arm='signed'
    a=pd.DataFrame(leads);a.to_csv(ROOT/'source_physical_leads.csv.gz',index=False)
    a.groupby(['role','domain','arm','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().to_csv(ROOT/'dynamic_domains.csv')
    b=pd.DataFrame(stats);b.to_csv(ROOT/'intervention_windows.csv.gz',index=False);b.groupby(['tag','mode','role','domain','file']).mse.mean().groupby(level=[0,1,2]).mean().to_csv(ROOT/'intervention_file_weighted.csv')
    b.groupby(['tag','mode','role','domain','file']).mse.mean().groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean().to_csv(ROOT/'intervention_equal_domain.csv')
if __name__=='__main__':main()
