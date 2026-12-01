"""Independently recompute registered reductions from individual scored windows."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"


def rows(name):
    path=OUT/name
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        return list(csv.DictReader(stream))


def check():
    tags=["forced_dev","forced_test","historical","sealed"]
    cat=json.loads((OUT/"catalog.json").read_text())["files"]
    effects={(v["cohort"],int(v["lo"]),int(v["hi"]),v["arm"],v["against"]):v for v in rows("comparisons.csv.gz")}
    clock=rows("clock_sealed.csv.gz")
    assert len(clock)==12*2*3*4*3
    names={r["case"] for r in cat if r["role"]=="sealed"}
    assert len(names)==12 and {r["condition"] for r in clock}==names
    intervals=rows("clock_contrasts.csv")
    checks={}
    for tag in tags:
        raw=rows("eval_"+tag+".csv.gz")
        distinct={(r["condition"],r["file"],r["origin"],r["seed"],r["arm"],r["lo"],r["hi"]) for r in raw}
        assert len(distinct)==len(raw)
        if tag=="sealed":
            assert {r["condition"] for r in raw}==names and len(raw)==2100
            assert all(abs(float(r["dt"])-.1)<.001 and abs(float(r["t_end"])-float(r["t0"])-99.9)<.2 for r in raw)
        # Independent nested grouping directly from raw rows. Each named contrast has the same files.
        strata=defaultdict(list)
        for r in raw:
            a,t,b,c=[float(r[k]) for k in ("mse","truth","change","cross")]
            assert a>=0 and abs(a-t-b+2*c)<2e-9
            strata[(int(r["lo"]),int(r["hi"]),r["arm"],r["condition"],r["file"])].append(a)
        conditions=defaultdict(list)
        for (l,h,arm,k,_),vs in strata.items():conditions[(l,h,arm,k)].append(mean(vs))
        by_arm=defaultdict(dict)
        for (l,h,arm,k),vs in conditions.items():by_arm[(l,h,arm)][k]=mean(vs)
        checked=0
        for key,item in effects.items():
            if key[0]!=tag:continue
            _,lo,hi,arm,base=key
            a=by_arm[lo,hi,arm];b=by_arm[lo,hi,base];assert set(a)==set(b)
            assert abs(mean(a.values())-float(item["mse"]))<2.e-12
            assert abs(100*(1-mean(a.values())/mean(b.values()))-float(item["gain"]))<2.e-8
            assert sum(a[k]<b[k]-1e-13 for k in a)<=int(item["wins"])<=sum(a[k]<b[k]+1e-13 for k in a)
            checked+=1
        checks[tag]=dict(raw_rows=len(raw),verified_contrasts=checked,conditions=len({r["condition"] for r in raw}))
    group=defaultdict(list)
    for r in clock:group[(r["condition"],int(r["stride"]),r["span"],r["history"],r["future"])].append(float(r["mse"]))
    for case in names:
        for span in ("frame200","tail200","common_20s"):
            vals=[mean(group[case,1,span,h,f]) for h in ("index","physical") for f in ("index","physical")]
            assert max(vals)-min(vals)<1e-9
    x=[mean(group[k,4,"common_20s","physical","physical"]) for k in sorted(names)]
    y=[mean(group[k,4,"common_20s","index","index"]) for k in sorted(names)]
    ent=next(r for r in intervals if (r["cohort"],r["stride"],r["span"],r["history"],r["future"],r["base_history"],r["base_future"])==
             ("sealed","4","common_20s","physical","physical","index","index"))
    assert abs(100*(1-mean(x)/mean(y))-float(ent["gain"]))<1e-8
    for path in (OUT/"model_lock.json",):
        lock=json.loads(path.read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==path.with_suffix(".sha256").read_text().strip()
        for name,digest in lock["assets"].items():
            assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==digest
    checks.update(clock_sealed_rows=len(clock),sealed_stride_one_max_allowed=1e-9,frozen_assets=len(lock["assets"]))
    (OUT/"release_checks.json").write_text(json.dumps(checks,indent=2,sort_keys=True)+"\n")
    print(json.dumps(checks,sort_keys=True))


if __name__=="__main__":check()
