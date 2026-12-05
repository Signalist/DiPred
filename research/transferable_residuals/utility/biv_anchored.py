"""Keep the chosen BIV point centre exactly fixed and fit just the two path-defect directions."""
import json
import sys
import numpy as np
import pandas as pd
import torch
from biv_defect import ROOT,restore_biv,restore_evolution,bpath,direction,all_direction
from utility_fit import device,preload,equal
from utility_eval import metrics


def physical(w,d,coef):
    return w+coef[0]*d+coef[1]*d.cumsum(2)


def fit2(data,w,d):
    z,_,s,e,rows=data;weights=torch.as_tensor(equal(rows),device=z.device,dtype=torch.float64)
    gram=torch.zeros(2,2,device='cuda',dtype=torch.float64)
    dot=torch.zeros(2,device='cuda',dtype=torch.float64)
    for j in range(0,len(z),8):
        ix=slice(j,j+8);u=torch.stack((d[ix],d[ix].cumsum(2)),1).flatten(2).double();y=(e[ix]-w[ix]).flatten(1).double()
        gram+=torch.einsum('b,bic,bjc->ij',weights[ix],u,u)/y.shape[1]
        dot+=torch.einsum('b,bic,bc->i',weights[ix],u,y)/y.shape[1]
    return torch.linalg.solve(gram+gram.trace()*1e-6*torch.eye(2,device=z.device),dot).float()


class BIVAnchored:
    def __init__(self,arm='evolution',seed=42):
        self.biv=restore_biv('biv',seed,2250)
        self.op=restore_evolution(seed) if arm=='evolution' else None
        self.linear=torch.load(ROOT/'utility_linear_transition.pt') if arm=='linear' else None
        self.arm=arm
        co=json.loads((ROOT/f'utility_biv_{seed}_anchored.json').read_text())
        self.co=torch.tensor(co[arm],device='cuda') if arm!='biv' else None

    @torch.inference_mode()
    def __call__(self,z,s,w=None):
        w=self.biv.location(z,s) if w is None else w
        if self.arm=='biv':return w
        return physical(w,direction(self.arm,z,w,self.op,self.linear),self.co)


@torch.inference_mode()
def run(seeds):
    device();tr=preload('fit');va=preload('source_selection')
    linear=torch.load(ROOT/'utility_linear_transition.pt')
    rows=[];fr=[]
    for seed in seeds:
        model=restore_biv('biv',seed,2250);op=restore_evolution(seed)
        w=bpath(tr,model);co={}
        for arm in ['evolution','linear','kinematic']:
            d=all_direction(arm,tr[0],w,op,linear)
            co[arm]=fit2(tr,w,d)
        (ROOT/f'utility_biv_{seed}_anchored.json').write_text(json.dumps({k:v.tolist() for k,v in co.items()},indent=2))
        print('frozen',seed,flush=True)
        for role,data in [('fit',tr),('source_selection',va)]:
            if role!='fit':w=bpath(data,model)
            z,_,s,e,meta=data
            for j in range(0,len(z),8):
                ix=slice(j,j+8);zw,ww,ee=z[ix],w[ix],e[ix]
                out={a:physical(ww,direction(a,zw,ww,op,linear),ck) for a,ck in co.items()};out['biv']=ww
                for arm,d in out.items():
                    vs=metrics(ee,d,ww);arr=torch.stack(list(vs.values()),1).tolist()
                    frm=(ee-d).square().mean((1,3,4)).tolist()
                    for m,q,curve in zip(meta[ix],arr,frm):
                        rows.append(dict(role=role,arm=arm,seed=seed,**m,**dict(zip(vs,q))))
                        if role=='source_selection':fr.extend(dict(role=role,arm=arm,seed=seed,**m,frame=t+1,mse=y) for t,y in enumerate(curve))
    p=pd.DataFrame(rows)
    p.to_csv(ROOT/'utility_anchored_windows.csv.gz',index=False);pd.DataFrame(fr).to_csv(ROOT/'utility_anchored_frames.csv.gz',index=False)
    cols=['mse','dynamic','mean','early','late','first','lag1','lag4','positive_gain','negative_cost','harmful_window']
    f=p.groupby(['role','arm','seed','re','file'])[cols].mean().reset_index()
    f.to_csv(ROOT/'utility_anchored_files.csv.gz',index=False)
    f.groupby(['role','arm','seed','re'])[cols].mean().groupby(['role','arm','seed']).mean().to_csv(ROOT/'utility_anchored_scores.csv')
    v=f[f.role=='source_selection'].groupby(['arm','re','file'])[cols].mean().reset_index()
    pairs=[]
    for col in ['mse','dynamic','negative_cost','positive_gain']:
        wide=v.pivot(index=['re','file'],columns='arm',values=col);rr=wide.index.get_level_values('re')
        rng=np.random.default_rng(51903);ids=np.stack([rng.choice(np.flatnonzero(rr==r),(8000,sum(rr==r)),replace=True) for r in sorted(set(rr))],1)
        for ref in ['biv','linear','kinematic']:
            a,b=wide.evolution.values,wide[ref].values
            change=100*(1-a[ids].mean((1,2))/b[ids].mean((1,2)).clip(1e-20))
            pairs.append(dict(metric=col,reference=ref,files=len(wide),wins=sum(a<b),score=a.mean(),reference_score=b.mean(),
                        gain=100*(1-a.mean()/b.mean()),lo=np.quantile(change,.025),hi=np.quantile(change,.975)))
    pd.DataFrame(pairs).to_csv(ROOT/'utility_anchored_pairs.csv',index=False)


if __name__=='__main__':run(list(map(int,sys.argv[1:])) or [42,43,44])
