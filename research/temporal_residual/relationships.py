"""Separate oracle sample-specific structure, stable training modes and usable predictability."""
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from .conditional import Conditional
from .data import OUT,correction,panel,simple
from .diagnose import gram
from .screen import MODELS


@torch.no_grad()
def main():
    spec=simple(42)
    net=Conditional(torch.load(MODELS/"conditioned-42.pt"))
    source_cov=None
    rows=[]
    lead_a,lead_b=np.triu_indices(20,1)
    lag=np.array(lead_b-lead_a)
    for role in ("fit","validation","calibration"):
        h,b,y,meta=panel(role)
        for start in range(0,len(h),12):
            x,p,t=h[start:start+12],b[start:start+12],y[start:start+12]
            d=correction(spec,x,p);e=t-(p+d)
            f=e.transpose(1,2).flatten(2)
            cov=f@f.transpose(1,2)
            if role=="fit":
                if source_cov is None: source_cov=cov.double().sum(0)
                else: source_cov+=cov.double().sum(0)
                continue
            cos,values=gram(e)
            fixed=torch.linalg.eigh(source_cov)[1][:,-4:].float()
            shared=(fixed.T@cov@fixed).diagonal(dim1=1,dim2=2).sum(1)/cov.diagonal(dim1=1,dim2=2).sum(1)
            pred=net(x,p,d)
            base=e.square().mean((1,2,3,4))
            pred_error=(e-pred).square().mean((1,2,3,4))
            for i,case in enumerate(meta[start:start+12]):
                pairs=cos[i,lead_a,lead_b].cpu().numpy()
                lag_fit=np.array([pairs[lag==j].mean() for j in range(1,20)])
                rows.append(dict(role=role,file=case["file"],start=case["start"],group=case["group"],aoa=case["aoa"],
                                 lag1=pairs[lag==1].mean(),lag6=pairs[lag==6].mean(),
                                 lag_pearson=np.corrcoef(lag,pairs)[0,1],
                                 lag_explained=1-np.var(pairs-lag_fit[lag-1])/np.var(pairs),
                                 top4=float(values[i,:4].sum()),shared4=float(shared[i]),mse=float(base[i]),
                                 corrected=float(pred_error[i]),gain=float(1-pred_error[i]/base[i])))
    z=pd.DataFrame(rows);z.to_csv(OUT/"relationships.csv",index=False)
    slopes=[]
    for role,v in z.groupby("role"):
        for field in ("lag1","top4","shared4","lag_explained"):
            for center in (False,True):
                a=v[[field,"gain"]]
                if center: a=a-a.groupby(v.file).transform("mean")
                slopes.append(dict(role=role,property=field,within_file=center,pearson=a.corr().iloc[0,1],
                                   spearman=a.corr("spearman").iloc[0,1]))
    pd.DataFrame(slopes).to_csv(OUT/"similarity-predictability.csv",index=False)


if __name__=="__main__":
    configure();main()
