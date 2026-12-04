"""Lagged residual alignment, temporal mean removal and same-trajectory wrong-origin control."""
import numpy as np
import pandas as pd
import torch
from .common import configure,base_model,forecast,panel,OUT


@torch.no_grad()
def main():
    configure()
    model=base_model(42)
    records=[]
    for role in ("fit","selection"):
        h,b,y,meta=panel(role)
        ids=[i for i in range(len(h)) if role!="fit" or i%29 in (0,4,8,12,16,20,24,28)]
        h,b,y=h[ids],b[ids],y[ids]
        meta=pd.DataFrame([meta[i] for i in ids])
        f=forecast(model,h,b)
        for name,err in [("B",y-b),("SimpleRes",y-f)]:
            for file_name,rows in meta.groupby("file"):
                r=err[rows.index]
                for centered in (False,True):
                    v=r-r.mean(2,keepdim=True) if centered else r
                    for lag in (1,5,10,19):
                        target=v[:,:,lag:]
                        past=v[:,:,:-lag]
                        for source,x in [("paired",past),("wrong_origin",past.roll(len(past)//2,0))]:
                            value=torch.stack([target.square(),x.square(),target*x,(target-x).square()],-1).mean((0,3,4)).cpu().numpy()
                            for ch,a in enumerate(value):
                                for lead,vals in enumerate(a,1+lag):
                                    records.append((role,file_name,name,centered,source,lag,ch,lead,*vals))
    d=pd.DataFrame(records,columns=["role","file","reference","centered","source","lag","channel","lead","target","past","dot","innovation"])
    d.to_csv(OUT/"lagged-errors.csv.gz",index=False)
    e=d.groupby(["role","reference","centered","source","lag"])[["target","past","dot","innovation"]].mean()
    e["correlation"]=e["dot"]/np.sqrt(e.target*e.past)
    e["persistence_gain"]=100*(1-e.innovation/e.target)
    e.to_csv(OUT/"lagged-summary.csv")
    n=pd.read_csv(OUT/"oracle-null.csv.gz").rename(columns={"application":"split"})
    n["split"]=np.where(n.split.isin(["odd","even"]),"interleaved","half")
    n=n[(n.orientation=="signed")].groupby(["role","split","file","pair"])[["mse","base"]].mean().unstack()
    rows=[]
    for (role,split),v in n.groupby(level=[0,1]):
        a=v.mse.same_file_other_origin-v.mse.paired
        b=v.base.paired
        ix=np.random.default_rng(765).integers(len(a),size=(5000,len(a)))
        vals=100*a.to_numpy()[ix].sum(1)/b.to_numpy()[ix].sum(1)
        rows.append((role,split,len(a),100*a.sum()/b.sum(),*np.quantile(vals,[.025,.975])))
    pd.DataFrame(rows,columns=["role","split","n","paired_minus_null_gain_pp","lo","hi"]).to_csv(OUT/"oracle-null-paired.csv",index=False)


if __name__=="__main__": main()
