"""Validate immutable products and full-length held-original trajectory evidence."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parent
MAIN_COUNTS={"preflight":5,"fit":75,"interventions":10,"budget":10,"persistent_context":10,
             "one_state_interventions":10,"observed_support":10,"long_budget":25}
SCOPES=("source_balanced","source_released","development","simulation")
WEIGHTS={"preflight":1,"fit":2,"interventions":2,"persistent_context":2,"one_state_interventions":2,
         "observed_support":2,"long_budget":3}


def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for rows in iter(lambda:f.read(1<<20),b""):
            d.update(rows)
    return d.hexdigest()


def check_receipts():
    a=Counter()
    for path in sorted(HERE.rglob("receipt.json")):
        info=json.loads(path.read_text())
        assert info.get("new_confirmation_opened",0)==info.get("new_native_denoises",0)==0,path
        for name,expected in info.get("products",{}).items():
            assert sha(path.parent/name)==expected,(path,name)
            a["verified_product_hashes"]+=1
        a["verified_receipts"]+=1
    return a


def check_fits(a):
    report={}
    for family,total in MAIN_COUNTS.items():
        result={"fits":total,"optimizer_updates":0}
        logs=sorted((HERE/family).rglob("train.csv"))
        assert len(logs)==total,(family,len(logs))
        for f in logs:
            with f.open(newline="") as stream:
                rows=list(csv.DictReader(stream))
            assert all(math.isfinite(float(x)) for row in rows for x in row.values()),f
            assert [int(row["step"]) for row in rows]==list(range(1,len(rows)+1)),f
            assert float(rows[0]["increment_energy"])==0 and float(rows[0]["decoder_gradient"])>0,f
            assert float(rows[1]["query_gradient"])>0 and float(rows[1]["initial_gradient"])>0,f
            p=json.loads((f.parent/"receipt.json").read_text())
            assert p["parameters"]==19616,f
            assert p.get("steps",p.get("updates"))==len(rows),f
            checkpoint=WEIGHTS.get(family,3 if len(rows)==1440 else 2)
            assert len(list(f.parent.glob("step*.pt")))==checkpoint,f
            result["optimizer_updates"]+=len(rows)
            a["verified_weights"]+=checkpoint
        report[family]=result
    return report


def check_leads(a):
    keys=["domain","panel","arm","checkpoint","seed","input_sha256","lead"]
    for f in sorted(HERE.rglob("*leads.csv.gz")):
        if f.name not in ("physical_leads.csv.gz","coarse_leads.csv.gz"):
            continue
        x=pd.read_csv(f,usecols=keys)
        assert not x.duplicated(keys).any(),f
        parts=x.groupby(keys[:-1]).lead.agg(["size","min","max"])
        assert ((parts["size"]==20)&(parts["min"]==1)&(parts["max"]==20)).all(),f
        a["verified_twenty_point_books"]+=1
    for scope in SCOPES:
        for folder in ("scores","action_summary","visible_residual","budget/scores","one_state_interventions/scores",
                       "interventions/scores","persistent_context/scores","observed_support/scores","long_budget/scores"):
            p=HERE/folder/scope/"receipt.json"
            info=json.loads(p.read_text())
            assert info["scope"]==scope,p
            if folder in ("scores","long_budget/scores"):
                assert info["seeds"]==[42,7,109],p


def check_graphs(a):
    for folder,expected in (("curves",36),("long_curves",28)):
        png=sorted((HERE/folder).glob("*.png"))
        assert len(png)==expected,(folder,len(png))
        for f in png:
            with Image.open(f) as z:
                assert z.size==(1500,600),f
        a["verified_5_to_2_plots"]+=len(png)


def main():
    counts=check_receipts()
    fits=check_fits(counts)
    check_leads(counts)
    check_graphs(counts)
    smoke=json.loads((HERE/"live_smoke.json").read_text())
    assert smoke["new_native_denoises"]==smoke["backbone"]["native_denoises"]==4
    assert smoke["true_future_used"] is False and smoke["new_confirmation_opened"]==0
    assert sha(HERE/"infer_split_state.py")==smoke["code"]
    timing=json.loads((HERE/"timing"/"receipt.json").read_text())
    assert timing["causality_and_sample_isolation"],timing
    info=json.loads((HERE/"parameter_inventory.json").read_text())
    assert info["new_trainable_parameters"]==19616 and info["new_native_denoises"]==0
    report=dict(counts,fits=fits,optimizer_updates=sum(v["optimizer_updates"] for v in fits.values()),
                new_native_denoises=4,new_confirmation_opened=0)
    (HERE/"verification.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
