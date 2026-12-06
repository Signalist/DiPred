"""Physical 20-lead, paired-file and signed-span summaries for the innovation study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alignment import render
from innovation_fields import ARMS
from kinematics_data import digest
from run_innovations import FROZEN, HERE, KEYS, RUNS, STEPS, read_json, write
from sampling_context.score_context import METRICS, boot, gain

FIELDS = ("fluctuation","target_fluctuation","fluct_corr","energy","dot","utility")
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","prior_final":"Prior strong neural",
          "spatial_history":"Frozen history-only spatial","frozen_calibrated":"Frozen calibrated motion",
          "aligned":"Aligned signed innovations","mismatched":"Energy-matched wrong time",
          "current":"Current signed direction","history":"Matched historical messages"}


def load(locations):
    data,diagnostics = [],[]
    for root in locations:
        p = read_json(root/"receipt.json")
        assert digest(root/"lock.json")==p["lock"]
        for file,value in p["products"].items():
            assert digest(root/file)==value
        seed = int(p["seed"])
        for arm in ARMS:
            path = root/arm/"receipt.json"
            assert digest(path)==p["arms"][arm]
            record = read_json(path)
            raw = root/arm/"physical_leads.csv.gz"
            assert record["products"][raw.name]==digest(raw)
            data.append(pd.read_csv(raw).assign(seed=seed))
        base = pd.read_csv(root/"references.csv.gz")
        for step in STEPS:
            data.append(base.assign(seed=seed,checkpoint=step))
        diagnostics.append(pd.read_csv(root/"oracle_leads.csv.gz").assign(seed=seed))
    return pd.concat(data,ignore_index=True),pd.concat(diagnostics,ignore_index=True)


def enrich(p):
    key = [*KEYS,"arm","seed","checkpoint"]
    assert p.groupby(key).lead.nunique().eq(20).all()
    assert not p.duplicated([*key,"lead"]).any()
    return p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),
                    late5=p.mse.where(p.lead.ge(16)),utility=2*p["dot"]-p.energy)


def shared_clock(p):
    t = p.loc[(p.rate.eq(1)&p.lead.mod(2).eq(0))|(p.rate.eq(2)&p.lead.le(10))].copy()
    return t.assign(physical_lead=np.where(t.rate.eq(1),t.lead//2,t.lead))


def compare(f, scope, metrics):
    pairs = [(a,FROZEN) for a in ARMS]
    pairs += [("aligned",b) for b in ARMS if b!="aligned"]
    pairs += [("current",b) for b in ("native","simple_refit","prior_final","spatial_history","empirical","fforma6")]
    rs = []
    for (panel,rate,step),part in f.groupby(["panel","rate","checkpoint"]):
        for seed in (0,*sorted(part.seed.unique())):
            p = part if seed==0 else part.loc[part.seed.eq(seed)]
            for m in metrics:
                wide = p.groupby(["group","file","arm"])[m].mean().unstack("arm")
                for a,b in pairs:
                    if a in wide and b in wide:
                        table = wide[[a,b]].dropna()
                        result=boot(table,gain)
                        if result:
                            rs.append(dict(scope=scope,panel=panel,rate=rate,checkpoint=step,seed=seed,metric=m,
                                arm=a,reference=b,files_improved=int((table[a]<table[b]).sum()),**result))
    return pd.DataFrame(rs)


def score(p, out, files):
    out.mkdir(parents=True,exist_ok=True)
    p = enrich(p)
    keys = ["panel","group","file","rate","arm","seed","checkpoint"]
    per_file=p.groupby(keys)[list(METRICS+FIELDS)].mean().reset_index()
    per_file.to_csv(out/"files.csv",index=False)
    common=shared_clock(p)
    common.groupby([*keys,"physical_lead"]).mse.mean().reset_index().to_csv(out/"common_clock.csv.gz",index=False,
                                                                            compression={"method":"gzip","mtime":0})
    pairs = pd.concat((compare(per_file,"whole",METRICS),compare(common,"common_clock",("mse",))),ignore_index=True)
    pairs.to_csv(out/"paired.csv",index=False)
    curve=p.groupby(["panel","file","rate","checkpoint","arm","lead"]).mse.mean()
    curve=curve.groupby(level=["panel","rate","checkpoint","arm","lead"]).mean().reset_index()
    curve.to_csv(out/"curves.csv",index=False)
    last = curve.checkpoint.max()
    for (panel,rate),t in curve.loc[curve.checkpoint.eq(last)].groupby(["panel","rate"]):
        pivot=t.pivot(index="lead",columns="arm",values="mse")
        render(pivot,{k:v for k,v in LABELS.items() if k in pivot},out/f"{panel}_rate{rate}")
    products = ("files.csv","common_clock.csv.gz","paired.csv","curves.csv",*(q.name for q in sorted(out.glob("*.png"))))
    write(out/"receipt.json",dict(code=digest(Path(__file__)),inputs=files,raw_leads=len(p),
          figures=sorted(q.name for q in out.glob("*.png")),products={k:digest(out/k) for k in products},
          independent_confirmation_opened=0))


def oracle(o, out):
    mids = ["panel","rate","file","arm","seed"]
    combined = []
    for scope,p in (("whole",o),("common_clock",shared_clock(o))):
        values = p.groupby(mids)[["frozen_mse","oracle_mse"]].mean().reset_index()
        pooled = values.groupby(["panel","rate","arm"])[["frozen_mse","oracle_mse"]].mean().reset_index()
        combined.append(pooled.assign(scope=scope,upper_gain=100*(1-pooled.oracle_mse/pooled.frozen_mse)))
    pd.concat(combined,ignore_index=True).to_csv(out/"target_informed_span.csv",index=False)
    proof=out/"receipt.json"
    record=read_json(proof)
    record["products"]["target_informed_span.csv"]=digest(out/"target_informed_span.csv")
    write(proof,record)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("runs",nargs="+")
    a=cli.parse_args()
    paths=[RUNS/k for k in a.runs]
    raw,spans=load(paths)
    score(raw,a.out,{p.name:digest(p/"receipt.json") for p in paths})
    oracle(spans,a.out)
