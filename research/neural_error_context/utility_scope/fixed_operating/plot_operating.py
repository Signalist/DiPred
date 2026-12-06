"""Generate 5:2 exact-20 physical MSE and Native-relative curves by cadence."""
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

COMMON={"native":"Native DiPred", "simple_refit":"SimpleRes refit",
        "strong_direct":"Strong direct", "history_center":"History-only refit",
        "logit":"Ordinary convex", "ridge":"Ordinary ridge"}
ADDED={
    "history":{"signed":"Signed continuity","unsigned":"Unsigned continuity","constant_native":"Train-only fixed native"},
    "ridge":{"split_signed":"Native mean/dynamic","split_history":"History mean/dynamic","shared":"Shared native coefficient"},
}

def scores(which):
    source = pd.read_csv(HERE/"physical_leads.csv.gz",low_memory=False)
    if which=="history":
        return source
    res=pd.read_csv(HERE/"ridge/physical_leads.csv.gz",low_memory=False)
    common=source[source.arm.eq("simple_refit")]
    return pd.concat((res,common),ignore_index=True)

def main():
    for spec,added in ADDED.items():
        out=(HERE if spec=="history" else HERE/"ridge")/"figures"
        out.mkdir(exist_ok=True)
        data=scores(spec)
        keys=["role","domain","rate","arm","lead"]
        per_file=data.groupby(keys+["file"]).mse.mean()
        table=per_file.groupby(level=keys).mean().reset_index()
        table.to_csv(out.parent/"curves.csv",index=False)
        labels=dict(COMMON,**added)
        for (role,domain,rate),g in table.groupby(["role","domain","rate"]):
            v=g[g.arm.isin(labels)].pivot(index="lead",columns="arm",values="mse")
            render(v,labels,out/f"{role}_{domain}_stride{rate}")

if __name__=="__main__":
    main()
