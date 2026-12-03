"""Summarize paired, epsilon-free physical gains on same-group/additional-window controls."""
import pandas as pd
import numpy as np
from .data import OUT,CFG


def main():
    logs = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*.*.*-*.csv"))])
    logs["gain"]=100*(1-logs.mse/logs.native)
    logs.to_csv(OUT/"training-curves.csv",index=False)
    data=pd.read_csv(OUT/"same-group.csv.gz")
    f=data.groupby(["method","point","file","group","aoa"],as_index=False)[["mse","native","Q","A"]].mean()
    f["gain"]=100*(1-f.mse/f.native)
    f.to_csv(OUT/"same-group-files.csv",index=False)
    print(f.groupby(["method","point"])[["mse","native","Q","A"]].mean().to_string())
    rows=[]
    for name in ("corr-direct","corr-rollout","legacy-direct","state-simple"):
        d=pd.read_csv(OUT/f"{name}.csv.gz")
        if "role" not in d:
            d["role"]="historical"
        if "method" not in d:
            d["method"]="simple"
        if "block" not in d:
            d["block"]=1
        for span,mx in ([("first20",1),("first200",10),("first400",20)] if name=="corr-rollout" else [("first20",1)]):
            table=d[d.block<=mx].groupby(["method","role","file","re"],as_index=False)[["native","mse","A","Q"]].mean()
            for (method,role),part in table.groupby(["method","role"]):
                for weighting,summary in [("file",part),("measured_Re",part.groupby("re").mean(numeric_only=True))]:
                    v=summary[["native","mse","Q","A"]].mean()
                    rows.append(dict(source=name,method=method,role=role,span=span,weighting=weighting,
                                     tracks=part.file.nunique(),gain=100*(1-v.mse/v.native),**v.to_dict()))
    pd.DataFrame(rows).to_csv(OUT/"historical-endpoints.csv",index=False)


if __name__=="__main__":
    main()
