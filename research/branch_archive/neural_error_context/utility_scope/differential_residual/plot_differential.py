"""Plot observed 20-point error curves with fixed physical cadence."""
import argparse
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

LABELS={"native":"Native DiPred", "simple_refit":"SimpleRes refit", "strong_direct":"Strong direct",
        "ridge":"Ordinary ridge", "history_center":"Frozen history", "history":"Refitted history",
        "potential":"Differential decoder", "direct":"Direct vector decoder", "unsigned":"Unsigned defects"}

def main(path):
    d=pd.read_csv(path/"curves.csv")
    figures=path/"figures"
    figures.mkdir(exist_ok=True)
    groups=["role","domain","rate","arm","lead"]
    d=d.groupby(groups,as_index=False).mse.mean()
    available=dict(LABELS)
    additions={"no_error":"Without observed errors", "history_anchor":"Native cues, history center",
               "history_anchor_withdrawal":"History center with query withdrawal"}
    available.update({k:v for k,v in additions.items() if k in set(d.arm)})
    for (role,domain,rate),f in d.groupby(groups[:3]):
        t=f[f.arm.isin(available)].pivot(index="lead",columns="arm",values="mse")
        render(t,available,figures/f"{role}_{domain}_stride{rate}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=HERE)
    a=p.parse_args()
    main(a.report)
