"""Compare physical errors, matched branches and relative-advantage predictions by file."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alignment import render
from hindcast_model import ARMS
from kinematics_data import digest
from run_hindcast import HERE,OUT,STEPS
from run_innovations import KEYS,read_json,write
from sampling_context.score_context import METRICS,boot,gain
from score_innovations import shared_clock

LABELS=dict(native="Native DiPred",simple_refit="SimpleRes",strong_native="Strong frozen Native",
            strict_history="Strict history",fit_blend="Fit rate/lead convex",inverse_auxiliary="Inverse-hindcast auxiliaries",
            signed="Signed residual",absolute="Absolute error",mispaired="Norm-matched wrong time",
            observed="Raw observed support",direct="Matched direct",convex="Learned convex combination",
            oracle_blend="Target-informed upper bound")


def collect(locations):
    points,risk=[],[]
    for root in locations:
        r=read_json(root/"receipt.json")
        assert r["freeze"]==digest(root/"lock.json")
        assert r["references"]==digest(root/"references.csv.gz") and r["relative_risk"]==digest(root/"relative_risk.csv")
        seed=r["seed"]
        ref=pd.read_csv(root/"references.csv.gz")
        points.extend(ref.assign(seed=seed,checkpoint=k) for k in STEPS)
        risk.append(pd.read_csv(root/"relative_risk.csv").assign(seed=seed))
        for a in ARMS:
            p=root/a/"receipt.json"
            assert digest(p)==r["arms"][a]
            raw=p.parent/"physical_leads.csv.gz"
            assert digest(raw)==read_json(p)["products"][raw.name]
            points.append(pd.read_csv(raw).assign(seed=seed))
    f=pd.concat(points,ignore_index=True)
    ids=[*KEYS,"seed","checkpoint","arm"]
    assert not f.duplicated([*ids,"lead"]).any() and f.groupby(ids).lead.nunique().eq(20).all()
    return (f.assign(first=f.mse.where(f.lead.eq(1)),early5=f.mse.where(f.lead.le(5)),
                     late5=f.mse.where(f.lead.ge(16)),utility=2*f["dot"]-f.energy),
            pd.concat(risk,ignore_index=True))


def compare(points,scope,metrics):
    pairs=[("signed",c) for c in (*ARMS[1:],"strong_native","strict_history","equal_blend","fit_blend","inverse_auxiliary")]
    pairs+= [(a,c) for a in ("observed","direct","convex","fit_blend") for c in ("strong_native","strict_history")]
    pairs+= [("observed","direct"),("observed","convex"),("fit_blend","convex"),
             ("strict_history","strong_native"),("oracle_blend","strong_native")]
    ans=[]
    for (panel,rate,step),r in points.groupby(["panel","rate","checkpoint"]):
        for seed in (0,*sorted(r.seed.unique())):
            use = r if seed==0 else r.loc[r.seed.eq(seed)]
            for k in metrics:
                wide=use.groupby(["group","file","arm"])[k].mean().unstack("arm")
                for a,b in pairs:
                    if a in wide and b in wide:
                        q=wide[[a,b]].dropna()
                        f=boot(q,gain)
                        if f:
                            ans.append(dict(panel=panel,rate=rate,checkpoint=step,scope=scope,seed=seed,
                              metric=k,arm=a,reference=b,positive=int((q[a]<q[b]).sum()),**f))
    return ans


def risk_summary(risk):
    out=[]
    key=["panel","rate","file","mode","first_lead","last_lead"]
    grouped=risk.groupby(key)[["predicted_gap","actual_gap"]].mean().reset_index()
    for (panel,rate,mode,first,last),p in grouped.groupby(["panel","rate","mode","first_lead","last_lead"]):
        z=p.actual_gap.to_numpy()
        y=p.predicted_gap.to_numpy()
        out.append(dict(panel=panel,rate=rate,mode=mode,first=first,last=last,files=len(z),
                        sign_accuracy=float(np.mean((z>0)==(y>0))),
                        baseline_native_accuracy=float(np.mean(z>0)),
                        pearson=float(np.corrcoef(z,y)[0,1]) if np.std(y)>0 else np.nan,
                        actual_native_gain=float(z.mean()),
                        model_selection_gain_over_native=float(np.mean(np.where(y<0,-z,0))),
                        target_informed_selection_gain_over_native=float(np.mean((-z).clip(0)))))
    return out


def main(destination,sources):
    frames,risk=collect(sources)
    keys=["panel","group","rate","file","checkpoint","seed","arm"]
    measures=(*METRICS,"energy","dot","utility","fluct_corr","fluctuation","target_fluctuation")
    dest=Path(destination)
    dest.mkdir(exist_ok=True,parents=True)
    per_file=frames.groupby(keys)[list(measures)].mean().reset_index()
    per_file.to_csv(dest/"files.csv",index=False)
    clock=shared_clock(frames)
    clock.groupby(keys+["physical_lead"]).mse.mean().reset_index().to_csv(dest/"common_clock.csv.gz",index=False,
                                                                         compression={"method":"gzip","mtime":0})
    lines=[*compare(per_file,"whole",METRICS),*compare(clock,"common_clock",("mse",))]
    pd.DataFrame(lines).to_csv(dest/"paired.csv",index=False)
    pd.DataFrame(risk_summary(risk)).to_csv(dest/"relative_risk.csv",index=False)
    curves=frames.groupby(["panel","file","rate","checkpoint","arm","lead"]).mse.mean()
    curves=curves.groupby(level=[k for k in curves.index.names if k!="file"]).mean().reset_index()
    curves.to_csv(dest/"curves.csv",index=False)
    for (panel,rate),r in curves[curves.checkpoint.eq(STEPS[-1])].groupby(["panel","rate"]):
        t=r.pivot(index="lead",columns="arm",values="mse")
        # The ideal label-informed combination stays in CSV, with deployable curves together in the plots.
        render(t,{k:v for k,v in LABELS.items() if k in t and k!="oracle_blend"},dest/f"{panel}_rate{rate}")
    names=("files.csv","common_clock.csv.gz","paired.csv","relative_risk.csv","curves.csv",*(p.name for p in dest.glob("*.png")))
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),runs={p.name:digest(p/"receipt.json") for p in sources},
          products={k:digest(dest/k) for k in sorted(names)},physical_leads=len(frames),
          new_native_denoises=0,independent_confirmation_opened=0))
    print(len(frames),"paired physical lead records",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("seeds",nargs="+")
    a=p.parse_args()
    main(a.out,[OUT/s for s in a.seeds])
