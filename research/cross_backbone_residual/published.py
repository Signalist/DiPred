"""Compare only exactly matching files/origins from the previously published TS branch."""
import pandas as pd
import numpy as np
from .data import ROOT,OUT,rows,write_json

def main():
    prev=ROOT/"research/revealed_residual_ts/results"
    rec=[]
    for role,old in [("dev","locked12"),("test","historical22")]:
        filenames={r["file"] for r in rows(role)}
        receipt=pd.read_csv(OUT/f"issues-{role}-dipred.csv.gz").set_index(["file","window"]).sort_index()
        original=pd.read_csv(prev/f"issues-fixed-{old}-42.csv.gz").set_index(["file","window"]).sort_index()
        assert receipt[["raw","history"]].equals(original.loc[receipt.index,["raw","history"]])
        for seed in (42,7,109):
            f=pd.read_csv(prev/"frames"/f"fixed-{old}-{seed}.csv.gz",usecols=["file","window","model","mse"])
            f=f[f.file.isin(filenames)&(f.window>1)]
            p=f.groupby(["model","file"]).mse.mean().groupby("model").mean()
            rec.extend(dict(role=role,model=k,seed=seed,mse=p[k],rho=100*(1-p[k]/p.raw))
                       for k in ["raw","b1","direct","mean","ts"])
    pd.DataFrame(rec).to_csv(OUT/"published-matched.csv",index=False)
if __name__=="__main__":main()
