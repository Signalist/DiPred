"""Compare orthogonal source corrections with ordinary free and convex alternatives."""

from pathlib import Path

import pandas as pd

from analyze_alignment import render
from kinematics_data import digest
from run_hindcast import HERE,OUT
from run_innovations import read_json,write
from train_span import OUT as SPAN,ARMS
from transfer_relative import comparison

DEST=HERE/"span_results"
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","strict_history":"Strict history",
        "strong_native":"Strong frozen Native","fit_blend":"Frozen fit blend","free_convex":"Learned convex",
        "free_signed":"Free signed residual","span_observed":"Orthogonal raw context",
        "span_direct":"Orthogonal direct","span_signed":"Orthogonal signed","span_mispaired":"Orthogonal mismatched"}


def main():
    frames=[]
    pins={}
    for seed in (42,7,109):
        root=SPAN/str(seed)
        p=read_json(root/"receipt.json")
        pins[str(seed)]=digest(root/"receipt.json")
        assert p["freeze"]==digest(root/"lock.json")
        source=OUT/str(seed)
        r=read_json(source/"receipt.json")
        refs=source/"references.csv.gz"
        assert r["references"]==digest(refs)
        f=pd.read_csv(refs)
        frames.append(f.assign(seed=seed))
        for arm in ARMS:
            t=root/arm
            receipt=read_json(t/"receipt.json")
            assert digest(t/"receipt.json")==p["arms"][arm]
            path=t/"physical_leads.csv.gz"
            assert digest(path)==receipt["products"][path.name]
            table=pd.read_csv(path)
            frames.append(table.loc[table.checkpoint.eq(600)].assign(arm="span_"+arm,seed=seed))
        for arm in ("signed","observed","convex"):
            t=source/arm
            receipt=read_json(t/"receipt.json")
            assert digest(t/"receipt.json")==r["arms"][arm]
            path=t/"physical_leads.csv.gz"
            assert digest(path)==receipt["products"][path.name]
            table=pd.read_csv(path)
            frames.append(table.loc[table.checkpoint.eq(600)].assign(arm="free_"+arm,seed=seed))
    runs=pd.concat(frames,ignore_index=True)
    complete=runs.assign(first=runs.mse.where(runs.lead.eq(1)),early5=runs.mse.where(runs.lead.le(5)),
                         late5=runs.mse.where(runs.lead.ge(16)))
    DEST.mkdir(exist_ok=True)
    score=[]
    for panel,t in complete.groupby("panel"):
        score.append(comparison(t).assign(panel=panel))
    pd.concat(score,ignore_index=True).to_csv(DEST/"paired.csv",index=False)
    curve=complete.groupby(["panel","rate","file","arm","lead"]).mse.mean()
    curve=curve.groupby(level=["panel","rate","arm","lead"]).mean().reset_index()
    curve.to_csv(DEST/"curves.csv",index=False)
    for (panel,rate),r in curve.groupby(["panel","rate"]):
        t=r.pivot(index="lead",columns="arm",values="mse")
        render(t,LABELS,DEST/f"{panel}_rate{rate}")
    keys=("paired.csv","curves.csv",*(p.name for p in sorted(DEST.glob("*.png"))))
    write(DEST/"receipt.json",dict(code=digest(Path(__file__)),sources=pins,joined_records=len(complete),
           products={k:digest(DEST/k) for k in keys},new_native_denoises=0,independent_confirmation_opened=0))
    print(len(complete),"orthogonal physical comparison lead records",flush=True)


if __name__=="__main__":
    main()
