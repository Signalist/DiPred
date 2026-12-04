"""Measure same-lead residual transfer across real reissues without online fitting."""
import sys
import numpy as np
import pandas as pd
from .data import rows,load,OUT


def collect(role):
    stats=[]
    for row in rows(role):
        x,b=load(row)
        residual=(x[1:].double()-b.double()).numpy()
        previous=residual[:-1];target=residual[1:]
        for label,d in [("same-lead",previous),("old-endpoint",np.broadcast_to(previous[:,:,-1:],previous.shape))]:
            def bylead(v):return v.mean((0,3,4))
            arrays=[bylead(target**2),bylead(d**2),bylead(d*target)]
            frame=pd.DataFrame(dict(before=arrays[0].ravel(),energy=arrays[1].ravel(),dot=arrays[2].ravel(),
                                    lead=np.tile(np.arange(1,21),2),channel=np.repeat(["u","v"],20)))
            stats.append(frame.assign(file=row["file"],mode=label))
    return pd.concat(stats)


def main():
    fit=collect("fit");keys=["mode","channel","lead"]
    g=fit.groupby(keys)[["dot","energy"]].mean()
    coef=(g["dot"]/g.energy).rename("fit_coefficient")
    out=[]
    for role in ("fit","selection","assessment"):
        df=(fit if role=="fit" else collect(role)).join(coef,on=keys)
        df["mse"]=df.before-2*df.fit_coefficient*df["dot"]+df.fit_coefficient**2*df.energy
        df["copy_mse"]=df.before-2*df["dot"]+df.energy
        out.append(df.assign(role=role))
    t=pd.concat(out);t.to_csv(OUT/"cross-window-transfer.csv.gz",index=False)
    for (role,mode),d in t.groupby(["role","mode"]):
        print(role,mode,100*(1-d.mse.mean()/d.before.mean()),"percent gain with fit-only coefficients")


if __name__=="__main__":
    main()
