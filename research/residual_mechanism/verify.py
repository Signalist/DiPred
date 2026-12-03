"""Verify cohort coverage, legal inference, selected checkpoints and publication bytes."""
import argparse
import hashlib
import json
import subprocess
import tarfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from research.corrector_simple_baseline.model import network
from research.structured_residual.core import Native
from research.dy_residual.data import digest,read_json,save_json
from research.dy_state.common import dataset
from .train import CFG,DEVICE,HERE,OUT,model,setup
from .long_data import load as long_load
from .score import validate_lock
from .long_score import specification,variants
from .predict import predict


def coverage(path,t,windows,nfiles,expected=None):
    keys=["seed","arm","file","start"]
    counts=Counter()
    for x in pd.read_csv(path,usecols=keys+["channel","lead","before","mse","direction","energy"],chunksize=120000):
        # Since rows are emitted in exact channel/lead order, check every complete or partial window.
        assert len(x)%(2*t)==0
        a=x.lead.to_numpy().reshape(-1,2,t)
        assert (a==np.arange(1,t+1)).all()
        c=x.channel.to_numpy().reshape(-1,2,t)
        assert (c[:,0]=="u").all() and (c[:,1]=="v").all()
        for key in keys:
            mat=x[key].to_numpy().reshape(-1,2*t)
            assert (mat==mat[:,:1]).all()
        good=np.isfinite(x[["before","mse","direction","energy"]]).all(axis=1)
        assert (x.mse[~good]==np.inf).all()
        sub=x[good]
        difference=(sub.before-sub.mse-sub.direction+sub.energy).abs()
        assert (difference <= 3e-11*(sub.before.abs()+sub.mse.abs()+sub.energy.abs())+1e-16).all()
        counts.update(map(tuple,x[keys].iloc[::2*t].to_numpy()))
    assert set(counts.values())=={1}
    starts=pd.DataFrame(list(counts),columns=keys).groupby(["arm","seed"])
    if expected is not None:
        assert set(starts.size().index)==expected,path
    assert starts.size().eq(windows).all() and starts.file.nunique().eq(nfiles).all()
    return len(counts)*2*t


def close(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=2e-11)


@torch.no_grad()
def audit():
    validate_lock()
    assert all(specification(m)==read_json(OUT/(m+"-freeze.json")) for m in ("long","frame"))
    matching=subprocess.check_output(["git","show",CFG["corr"]+":research/corrector_simple_baseline/model.py"])
    assert matching==(HERE.parent/"corrector_simple_baseline/model.py").read_bytes()
    native=Native(device=DEVICE)
    assert not any(v.requires_grad for v in native.parameters())
    for proto,n in (("cross",41),("same",23)):
        fit,select=([r["file"] for r in dataset(proto,k)[1]] for k in ("fit","selection"))
        test=[r["file"] for r in dataset(proto,"assessment")[1]]
        assert len(set(fit))==n and not (set(fit)&set(select) or set(fit)&set(test) or set(select)&set(test))
        scores=pd.read_csv(OUT/proto/"seeds.csv")
        sel=scores[scores.role=="selection"].set_index(["arm","seed"])
        for seed in CFG["seeds"]:
            r=read_json(OUT/proto/str(seed)/"training.json")
            for a,info in r["methods"].items():
                eligible=[(np.mean(x["selection"]),x["step"]) for x in info["history"] if x["step"]]
                assert len(eligible)==7 and min(eligible)[1]==info["selected"]
                assert info["steps"]==480 and info["windows"]==1920
                close(sel.loc[(a,seed),"mse"],info["selection"])
        assert set((scores[scores.arm=="Native"]).seed)=={0}
    h,b,y=dataset("cross","selection")[0]
    h,b,y=[v[:2].to(DEVICE) for v in (h,b,y)]
    base=model("SimpleRes")
    base.load_state_dict(torch.load(OUT/"cross/42/SimpleRes-physical.pt",map_location=DEVICE))
    simple=network(DEVICE)
    simple.load_state_dict(base.encoder.state_dict())
    close(base(h,b).cpu().numpy(),(.02*simple((h-native.mean)/native.std,(b-native.mean)/native.std)).cpu().numpy())
    tgt=model("Tangent")
    tgt.load_state_dict(torch.load(OUT/"cross/42/Tangent-physical.pt",map_location=DEVICE))
    assert not tgt(h,torch.ones_like(b)).any()
    assert torch.allclose(predict(h,native,tgt),native(h)+tgt(h,native(h)))
    same=read_json(OUT/"panels.json")
    assert len({r["re"] for r in same["foil"]})==len(same["foil"])==13
    totals={}
    cohorts={"cross":{"fit":(123,41),"selection":(10,5),"assessment":(24,12),"cross22":(44,22),"foil":(26,13)},
             "same":{"fit":(69,23),"selection":(27,9),"assessment":(27,9)},
             "long":{"selection":(10,5),"assessment":(24,12)},"frame":{"selection":(10,5),"assessment":(24,12)}}
    for m,roles in cohorts.items():
        for role,(windows,nfiles) in roles.items():
            if m in ("cross","same"):
                named={f"{kind}-{loss}{suffix}" for kind,losses in CFG["arms"].items()
                       for loss in losses for suffix in ("","-final")}
                named.update(f"Tangent-{loss}/{edit}" for loss in ("physical","standard")
                             for edit in CFG["interventions"] if edit!="zero")
                named.update("Tangent-physical/from-"+arm for arm in ("SimpleRes-physical","Wide-physical"))
                fixed={"Native","oracle-tangent","oracle-warp","oracle-shifted"}
                fixed.update(f"{kind}-{loss}" for kind in ("Motion","LeadOnly") for loss in ("physical","standard"))
                expected={(arm,seed) for arm in named for seed in CFG["seeds"]}|{(arm,0) for arm in fixed}
            else:
                names={a+"@"+path for a,_,path in variants(m)}
                expected={(arm,seed) for arm in names for seed in CFG["seeds"]}|{("Native",0)}
                steps={(arm+"/"+stage,seed) for arm,seed in expected if arm.endswith("@closed")
                       for stage in ("immediate","inherited")}
                coverage(OUT/m/(role+"-flow.csv.gz"),200,windows,nfiles,steps)
                costs=pd.read_csv(OUT/m/(role+"-cost.csv"))
                for row in costs.itertuples():
                    expected_calls=(9 if m=="long" else 199)*int(np.ceil(windows/12)) if row.arm.endswith("@closed") else 0
                    assert row.extra_native_batches==expected_calls
            totals[m+"-"+role]=coverage(OUT/m/(role+"-raw.csv.gz"),20 if m in ("cross","same") else 200,windows,nfiles,expected)
        if m in ("long","frame"):
            df=pd.read_csv(OUT/m/"seeds.csv")
            val=df[df.role=="selection"].set_index(["arm","seed"])
            for seed in CFG["seeds"]:
                for a,v in read_json(OUT/m/str(seed)/"training.json")["methods"].items():
                    path=a.split("_")[0] if m=="long" else "open"
                    close(val.loc[(a+"@"+path,seed),"mse"],v["mse" if m=="long" else "selection"])
    for role,(windows,nfiles) in cohorts["long"].items():
        expected={(arm,seed) for arm in ("SimpleRes","Tangent","FrameDirect") for seed in CFG["seeds"]}
        totals["pulse-"+role]=coverage(OUT/("pulse-"+role+".csv.gz"),200,windows,nfiles,expected)
    # Replay the closed-loop deployment entry point on actual long-horizon records.
    (h,b,y),cases=long_load("assessment")
    h,y=h[:2].to(DEVICE),y[:2].to(DEVICE)
    tgt.load_state_dict(torch.load(OUT/"long/42/closed_Tangent-physical.pt",map_location=DEVICE))
    result=predict(h,native,tgt,200)
    scored=pd.read_csv(OUT/"long/assessment-raw.csv.gz")
    case=scored[(scored.arm=="closed_Tangent-physical@closed")&(scored.seed==42)&(scored.file==cases[0]["file"])]
    assert len(case)==800 and cases[0]["file"]==cases[1]["file"]
    close(float((result.double()-y.double()).square().mean()),case.mse.mean())
    for f in (OUT/"figures").glob("*.png"):
        if f.name.endswith(("-rate.png","-mse.png")):
            assert Image.open(f).size==(1600,640)
    return dict(score_rows=totals,checks=["all windows/leads/channels","physical identity on finite rows",
                "nonfinite forecasts retained","fit/validation/development separation","locked weights and sources",
                "validation choices against independent scoring","corr SimpleRes equivalence","frozen backbone",
                "flat-field zero tangent","history-only deployment replay","5:2 curves"])


def package(receipt):
    archive=OUT/"models.tar.gz"
    weights=sorted(OUT.rglob("*.pt"))
    assert len(weights)==170,len(weights)
    with tarfile.open(archive,"w:gz") as tar:
        for p in weights:
            tar.add(p,arcname=str(p.relative_to(OUT)))
    with tarfile.open(archive) as tar:
        for p in weights:
            assert hashlib.sha256(tar.extractfile(str(p.relative_to(OUT))).read()).hexdigest()==digest(p)
    receipt.update(archived_checkpoints=len(weights),archive_sha256=digest(archive))
    save_json(OUT/"verification.json",receipt)
    for log in OUT.glob("*.log"):
        log.write_text("".join(line.rstrip()+"\n" for line in log.read_text().splitlines()))
    files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.suffix!=".pt" and p.name!="SHA256SUMS")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(f)}  {f.relative_to(OUT)}\n" for f in files))
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    setup()
    package(audit())
