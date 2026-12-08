"""File-paired intervals for state and restart interventions."""
import pandas as pd
from .common import OUT
from .summarize import interval


def main():
    rows=[]
    for role in ("calibration","test","cylinder","reserve","gap"):
        d=pd.read_csv(OUT/("transition.csv.gz" if role=="calibration" else f"held-state-{role}.csv.gz"))
        if role=="calibration": d=d[d.role==role]
        d=d[(d.kind=="stencil")&(d.lead>=11)]
        for k,g in d.groupby("interval"):
            v=g.groupby("file")[["mse","base"]].mean()
            rows.append(("state",role,str(k),"SimpleRes",len(v),*interval(v.mse,v.base)))
    for role in ("test","cylinder","reserve","gap"):
        d=pd.read_csv(OUT/f"held-span-{role}.csv.gz")
        for (name,k),g in d.groupby(["name","rank"]):
            v=g.groupby("file")[["mse","base"]].mean()
            rows.append(("spatial_span",role,f"{name}/{k}","no projection",len(v),*interval(v.mse,v.base)))
    d=pd.read_csv(OUT/"clock-reset.csv.gz")
    for (name,block),g in d.groupby(["name","block"]):
        for measured,v in g.groupby("measured"):
            w=v.groupby(["file","restart"]).mse.mean().unstack()
            rows.append(("clock","calibration",f"{name}/{block}/measured={measured}","continue",len(w),*interval(w[True],w[False])))
    d=pd.read_csv(OUT/"intervention.csv.gz")
    for (name,block),g in d[d.block>4].groupby(["method","block"]):
        v=g.groupby(["file","replacement"]).mse.mean().unstack()
        for variant in v:
            if variant!="issued":
                rows.append(("replace","calibration",f"{name}/{block}/{variant}","issued",len(v),*interval(v[variant],v.issued)))
    pd.DataFrame(rows,columns="experiment role condition ref n gain lo hi".split()).to_csv(OUT/"mechanism-paired.csv",index=False)


if __name__=="__main__": main()
