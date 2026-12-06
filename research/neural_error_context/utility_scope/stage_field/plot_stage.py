"""Display all measured lead errors and Native-relative improvement at 5:2."""
import argparse
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

LABELS={"native":"Native DiPred","simple_refit":"SimpleRes refit","strong_direct":"Strong direct",
        "ridge":"Ordinary ridge","fixed_H":"Frozen X-only center","fixed_F":"Frozen final-only center",
        "stage":"Matched stages","final":"Final-only cues","last":"Last-stage cue","shifted":"Spatially displaced cues",
        "history":"Matched X-only refit"}


def run(path):
    df=pd.read_csv(path/"curves.csv")
    cols=["role","domain","rate","arm","lead"]
    df=df.groupby(cols,as_index=False).mse.mean()
    pictures=path/"figures"
    pictures.mkdir(exist_ok=True)
    for (role,domain,rate),group in df.groupby(cols[:3]):
        q=group.pivot(index="lead",columns="arm",values="mse")
        display={a:v for a,v in LABELS.items() if a in q}
        render(q,display,pictures/f"{role}_{domain}_stride{rate}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=HERE)
    a=p.parse_args()
    run(a.report)
