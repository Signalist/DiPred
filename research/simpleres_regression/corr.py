"""Replay CORR's free neural rollout, direct Simple, and calibrated direct controls."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research.corrector_simple_baseline.model import network
from research.corrector_baseline_recovery import legacy
from research.structured_residual.core import Native
from .data import OUT, ROOT, RAW, CFG, CACHE, make, save
from .metrics import rows

SOURCE = ROOT.parent/"Corrector-no-gt"
sys.path.insert(0,str(ROOT/"Corrector-no-gt"))
from neural import load_net
from flow import fields
from research.residual_20to20.data import digest


@torch.no_grad()
def rollout():
    src = ROOT/"Corrector-no-gt"
    native = Native()
    model = load_net("nnfree",20,42)
    specs = json.loads((ROOT/"results/residual_dynamics/protocol.json").read_text())["records"]["test"]
    cases = [dict(r,start=s) for s in (400,40) for r in specs]
    raw = []
    for i in range(0,len(cases),6):
        batch = cases[i:i+6]
        h = h0 = hbase = fields(batch,0,20)
        truth = fields(batch,20,400)
        for j in range(20):
            b,n = native(h),native(hbase)
            y = truth[:,:,20*j:20*j+20]
            d = model(h0,h,b,20*j)
            h,hbase = b+d,n
            raw.append(rows(batch,y-b,d,method="own_step",block=j+1))
            raw.append(rows(batch,y-n,h-n,method="free_rollout",block=j+1))
    raw = pd.concat(raw)
    raw.to_csv(OUT/"corr-rollout.csv.gz",index=False)
    ref = pd.read_csv(src/"results/test_summary.csv").query("stride==20 and seed==42 and arm=='nnfree'")
    for span,maximum in [("first20",1),("mean200",10),("mean400",20)]:
        v = raw.query("method=='free_rollout' and block<=@maximum")
        print(span, v[["native","mse"]].mean().to_dict(),flush=True)
        same = ref[ref.span==span]
        if len(same):
            assert abs(same.mse.item()-v.mse.astype(float).mean()) < 3e-9
    print("nnfree params",sum(p.numel() for p in model.parameters()),ref[["span","mse"]].to_dict("records"),flush=True)


@torch.no_grad()
def direct():
    path = OUT.parent/"references"
    verify = json.loads((path/"single_window_residual_verification.json").read_text())
    ref = pd.read_csv(path/"single_window_residual_windows.csv.gz")
    native = Native()
    data = json.loads((ROOT/"results/residual_dynamics/protocol.json").read_text())["records"]
    records = {r["file"]:r for rs in data.values() for r in rs}
    result=[]
    for role in ("source_selection","development","historical"):
        starts = {}
        for f,s in verify["starts"][role]:
            starts.setdefault(f,[]).append(s)
        h,b,y,cases = make("corr-"+role,[records[f] for f in starts],lambda r: starts[r["file"]])
        for seed in (7,42):
            p = path/f"single_window_residual_simple_{seed}.pt"
            s = torch.load(p,map_location="cuda")
            assert s["backbone"]==verify["backbone"]==native.provenance()["checkpoint_sha256"]
            m = network("cuda")
            m.load_state_dict({k[len("head."):]:v for k,v in s["model"].items()})
            d = torch.cat([m((x-native.mean)/native.std,(f-native.mean)/native.std)*.02
                           for x,f in zip(h.split(4),b.split(4))])
            table = rows(cases,y-b,d,seed=seed,role=role)
            found = table.groupby(["file","start"]).mse.mean().sort_index()
            prior = ref.query("arm=='simple' and seed==@seed and dataset==@role").set_index(["file","origin"]).mse.sort_index()
            np.testing.assert_allclose(found.to_numpy(),prior.to_numpy(),rtol=5e-6,atol=2e-10)
            result.append(table)
            print(role,seed,"max score difference",np.max(abs(found.values-prior.values)),flush=True)
    pd.concat(result).to_csv(OUT/"corr-direct.csv.gz",index=False)


@torch.no_grad()
def calibrated():
    # The historical control runtime is optional. Re-issue the released heads if absent.
    if not (legacy.OLD / "late/issued.pt").is_file():
        from .evaluate import ref_delta
        native = Native()
        frame = pd.read_csv(OUT/"legacy_replay_windows.csv")
        source = json.loads((ROOT/"metadata/manifest.json").read_text())["files"]
        lookup = {r["file"]:r for cohort in source.values() for r in cohort}
        result = []
        for role,group in frame.groupby("split"):
            files = group.file.unique()
            h,b,y,meta = make("legacy-"+role,[lookup[f] for f in files],
                              lambda r:group[group.file==r["file"]].start.tolist())
            for old,label in (("Block","rescrct_block"),("XP","additive_XP")):
                d=torch.cat([ref_delta(old,x,p,native) for x,p in zip(h.split(1),b.split(1))])
                result.append(rows(meta,y-b,d,method=label,role=role))
        pd.concat(result).to_csv(OUT/"legacy-direct.csv.gz",index=False)
        return
    native = Native()
    result=[]
    for role in ("calibration","development","late","future"):
        xy = legacy.load(legacy.OLD_XY/f"{role}.pt")
        b = legacy.load(legacy.OLD_P/f"{role}.pt")["p"]
        data = legacy.load(legacy.OLD/role/"issued.pt")
        records = json.loads((ROOT/"metadata/manifest.json").read_text())["files"]
        lookup={x["file"]:x for group in records.values() for x in group}
        cases=[dict(lookup[x["file"]],start=x.get("start",x.get("origin"))) for x in xy["meta"]]
        for method in ("rescrct_block","additive_XP"):
            d = (data[method]-b)*native.std.cpu()
            result.append(rows(cases,(xy["y"]-b)*native.std.cpu(),d,method=method,role=role))
    pd.concat(result).to_csv(OUT/"legacy-direct.csv.gz",index=False)


if __name__=="__main__":
    import os
    import flow
    flow.RAW = RAW
    rollout()
    direct()
    calibrated()
