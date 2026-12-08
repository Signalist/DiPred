"""Validate saved hashes, replay counts, training guards and whole-window evidence."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image


def sha(path):
    out=hashlib.sha256()
    with path.open("rb") as file:
        for b in iter(lambda:file.read(1<<20),b""):
            out.update(b)
    return out.hexdigest()


def main():
    base=Path(__file__).resolve().parent
    counts=Counter()
    for p in sorted(base.rglob("receipt.json")):
        r=json.loads(p.read_text())
        assert r.get("new_native_denoises",0)==r.get("new_confirmation_opened",0)==0,p
        for name,h in r.get("products",{}).items():
            assert sha(p.parent/name)==h,(p,name)
            counts["sha256_verified"]+=1
        counts["verified_receipts"]+=1
    families={"fit":75,"utility_issuance":12,"query_controls":15,"substitutes":10,"crossfit_center":10,"crossfit_free":5}
    for folder,count in families.items():
        paths=sorted((base/folder).rglob("train.csv"))
        assert len(paths)==count,(folder,len(paths))
        for p in paths:
            with p.open(newline="") as f:
                r=list(csv.DictReader(f))
            assert [int(i["step"]) for i in r]==list(range(1,481)),p
            assert all(math.isfinite(float(value)) for row in r for value in row.values()),p
            assert float(r[0]["query_gradient"])==0. and float(r[1]["query_gradient"])>0.,p
            assert float(r[0]["decoder_gradient"])>0.,p
            if "increment_energy" in r[0]:
                assert float(r[0]["increment_energy"])==0.,p
            else:
                assert float(r[0]["along_energy"])==float(r[0]["outside_energy"])==0.,p
            assert len(list(p.parent.glob("step*.pt")))==2,p
            assert json.loads((p.parent/"receipt.json").read_text())["parameters"]==20400,p
            counts["fit_updates"]+=len(r)
    keys=["domain","panel","arm","checkpoint","seed","input_sha256","lead"]
    for p in sorted(base.rglob("physical_leads.csv.gz")):
        a=pd.read_csv(p,usecols=keys)
        counts["twenty_point_books"]+=1
        assert not a.duplicated(keys).any(),p
        g=a.groupby(keys[:-1]).lead.agg(["size","min","max"])
        assert ((g["size"]==20)&(g["min"]==1)&(g["max"]==20)).all(),p
    for stage in ["source_balanced","source_released","development","simulation"]:
        for family in ["scores","query_scores","raw_direction_scores","crossfit_free/scores"]:
            r=json.loads((base/family/stage/"receipt.json").read_text())
            assert r["scope"]==stage
            if family=="scores":
                assert r["seeds"]==[42,7,109]
    images=sorted((base/"curves").glob("*.png"))
    assert len(images)==36
    for pic in images:
        with Image.open(pic) as f:
            assert f.size==(1500,600),pic
    trial=json.loads((base/"invalid_crossfit_pilot"/"receipt.json").read_text())
    assert trial["updates"]==960 and trial["whole_cohort_result"] is None
    smoke=json.loads((base/"live_smoke.json").read_text())
    assert smoke["new_native_denoises"]==smoke["online"]["native_denoises"]==4
    assert smoke["new_confirmation_opened"]==0 and smoke["true_future_used"] is False
    assert sha(base/"infer_scalar.py")==smoke["code"]
    report=dict(counts,fit_families=families,invalid_optimizer_attempts=trial["updates"],verified_plots=len(images),
                new_native_denoises=4,new_confirmation_opened=0)
    (base/"verification.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
