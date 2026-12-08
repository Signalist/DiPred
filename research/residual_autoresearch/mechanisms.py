"""Offline-only mechanistic estimates with trajectories as the resampling unit."""
import numpy as np
import pandas as pd
from .record import OUT
from .analysis import paired


def summarize(frame,groups,ref):
    out=[]
    for key,df in frame.groupby(groups):
        for section,mask in [("lead1",df.lead==1),("lead2",df.lead==2),("leads3-5",df.lead.between(3,5)),("tail",df.lead>=11)]:
            d=df[mask].groupby("file")[["mse",ref]].mean()
            if d.empty:continue
            a,b=d.mse,d[ref]
            point,lo,hi,wins=paired(a,b)
            out.append((*key,section,len(d),a.mean(),b.mean(),point,lo,hi,wins))
    return pd.DataFrame(out,columns=groups+["section","files","mse","reference_mse","gain","lo","hi","wins"])


def main():
    oracle=OUT/"oracle"
    arms=[]
    for p in sorted(oracle.glob("OFFLINE-*-S-*-*-1000.csv.gz")):
        _,role,s,k,seed,_=p.name.split("-")
        f=pd.read_csv(p);f["role"]=role;f["kind"]=s+"-"+k;f["seed"]=int(seed);arms.append(f)
    d=pd.concat(arms)
    groups=["role","kind","refresh"]
    summarize(d,groups,"simple_mse").to_csv(oracle/"state-effects.csv",index=False)
    avg=d.groupby(groups+["lead","file"])[["mse","simple_mse","perturbation_gain"]].mean().groupby(level=[0,1,2,3]).mean()
    avg["repair"]=100*(1-avg.mse/avg.simple_mse)
    avg.to_csv(oracle/"state-leads.csv")
    groups=["family","training","reveal"]
    arms=[]
    for p in sorted(oracle.glob("OFFLINE-I2-*.csv.gz")):
        df=pd.read_csv(p);df["training"]=p.name[len("OFFLINE-I2-"):-len(".csv.gz")];df["family"]="two-state"
        arms.append(df.rename(columns={"mode":"reveal"}))
    for p in sorted(oracle.glob("OFFLINE-anchor-*.csv.gz")):
        df=pd.read_csv(p);df["training"]=p.name[len("OFFLINE-anchor-"):-len(".csv.gz")]
        df["family"]="anchor";df["reveal"]=df.true_init.map({True:"one",False:"legal"});arms.append(df)
    df=pd.concat(arms)
    summarize(df,groups,"simple_mse").to_csv(oracle/"anchor-inertia-effects.csv",index=False)
    two=df[(df.family=="two-state")&(df.reveal=="two")&(df.lead>=11)].groupby(["file","training"]).mse.mean().unstack()
    if "two-duplicate" in two:
        gain,lo,hi,wins=paired(two["two"],two["two-duplicate"])
        pd.DataFrame([dict(gain=gain,lo=lo,hi=hi,files=len(two),wins=wins)]).to_csv(oracle/"two-state-vs-duplicate.csv",index=False)
    x=pd.read_csv(oracle/"OFFLINE-crossfit-innovation.csv.gz")
    rows=[]
    for role,g in x.groupby("role"):
        w=g.groupby(["file","view"]).mse.mean().unstack()
        for view in w:
            rows.append((role,view,len(w),w[view].mean(),*paired(w[view],w.zero)))
    pd.DataFrame(rows,columns="role view files mse gain lo hi wins".split()).to_csv(oracle/"innovation-effects.csv",index=False)


if __name__=="__main__":main()
