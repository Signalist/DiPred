"""Score every frame, including calibrated conditional history/backbone choices."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from utility_scope.dynamics.train import HERE,NAMES,batches
from scope_issue import restore
from network import representation,issue
from physical_metrics import rows as physical_rows
from fit_state import device
from report_fields import contrast
from utility_probe import summary,pred
from state_data import file_hash

class FieldsSuite:
    def __init__(self,arms,seeds):
        self.models={(arm,seed):restore(arm,seed) for arm in arms for seed in seeds}
        self.utility=json.loads((HERE/'utility_weights.json').read_text())
    @torch.inference_mode()
    def __call__(self,x,bank):
        out=dict(zip(NAMES,bank.unbind(2)))
        for mode in sorted(set(k[0] if k[0] in ('history','raw_action') else 'full' for k in self.models)):
            ff,pp,t=representation(x,bank,mode)
            if mode=='full':
                for view in ('constant','activity','disagreement','law_power','law_signed'):
                    w=pred(summary(ff.cpu(),view),self.utility['B-T'][view])
                    out['probe_'+view]=out['T']+torch.as_tensor(w,device=x.device,dtype=x.dtype)[:,None,None,None,None]*(out['B']-out['T'])
            for (a,s),n in self.models.items():
                if (a if a in ('history','raw_action') else 'full')==mode:out[f'{a}_{s}']=issue(n,ff,pp,t)
        return out

def source_iterator(role):
    return batches(role)
@torch.inference_mode()
def score(role,arms,seeds):
    device();suite=FieldsSuite(arms,seeds);records=[]
    for x,b,y,meta in source_iterator(role):
        x,b,y=[z.cuda() for z in (x,b,y)];forecasts=suite(x,b)
        for name,p in forecasts.items():records+=physical_rows(meta,name,p,y,forecasts['T'])
    df=pd.DataFrame(records);df.to_csv(HERE/f'{role}_leads.csv.gz',index=False)
    if role in ('confirmation','replication'):
        ledger=json.loads((HERE.parents[1]/f'{role}_lineage.json').read_text())
        df=df.merge(pd.DataFrame(ledger['files'])[['domain','file','unique']],on=['domain','file'],validate='many_to_one');df=df[df.unique]
    met=['mse','lag1','lag4','dynamic','mean_field','dot','energy','fluct_corr']
    a=df.groupby(['domain','file','arm'])[met].mean().groupby(['domain','arm']).mean();a.to_csv(HERE/f'{role}_physical.csv')
    out=[]
    for dom,g in df.groupby('domain'):
        for rate,group in [('both',g),*((str(k),v) for k,v in g.groupby('rate'))]:
            for metric in ['mse','dynamic','lag4']:
                t=group.groupby(['file','arm'])[metric].mean().unstack()
                for s in seeds:
                    name=f'field_{s}'
                    if name in t:
                        for ref in t:
                            if ref!=name:out.append(dict(domain=dom,rate=rate,metric=metric,arm=name,ref=ref,**contrast(t[name],t[ref])))
    pd.DataFrame(out).to_csv(HERE/f'{role}_pairs.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');p.add_argument('--arms',nargs='+',default=['field','power','blend','activity','history','raw_action']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);a=p.parse_args()
    for role in a.roles:score(role,a.arms,a.seeds)
