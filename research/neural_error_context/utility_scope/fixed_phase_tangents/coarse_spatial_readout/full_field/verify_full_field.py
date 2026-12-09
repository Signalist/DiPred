"""Verify model, source/evaluation identity and two target-free physical replays."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

from PIL import Image
import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import trusted
from innovation_packets import numeric_inputs, numeric_targets
from stage_refinement_fields import filestamp

from field_data import FORECAST, HERE, archive, development
from issue_full_field import issue
from spatial_model import ARMS, SpatialCorrector
from train_full_field import OUT, SEEDS, STEPS, risk


def check_receipts():
    fit_count=0
    for p in sorted(OUT.rglob("receipt.json")):
        rec=json.loads(p.read_text())
        assert rec["new_native_denoises"]==0 and rec["new_confirmation_opened"]==0
        assert all(filestamp(p.parent/name)==val for name,val in rec["products"].items())
        if (p.parent/"train.csv").exists():
            l=pd.read_csv(p.parent/"train.csv")
            v=pd.read_csv(p.parent/"validation.csv")
            assert l["update"].tolist()==list(range(1,STEPS[-1]+1))
            assert set(STEPS)<=set(v["update"])
            assert l.loc[0,"energy"]==0 and v.loc[0,"energy"]==0
            assert l.loc[1,["encoder_gradient","state_gradient","decoder_gradient"]].min()>0
            assert np.isfinite(l.to_numpy()).all()
            assert rec["parameters"]==sum(x.numel() for x in SpatialCorrector().parameters())
            fit_count+=1
    for seed in SEEDS:
        fit=OUT/"fits"/str(seed)
        r=trusted(fit,"draws.csv")
        assert r["oof_source_anchor"] and not set(r["source_groups"])&set(r["held_groups"])
        draws=pd.read_csv(fit/"draws.csv",header=None)
        assert draws.shape==(384,4) and draws.max().max()<224
    assert fit_count==(len(ARMS)+4)*len(SEEDS)
    return fit_count


def content_lineage():
    from acquire import fingerprint
    train,m,_=archive("fit")
    assert [fingerprint(q) for q in m["x"]]==train.x_sha.tolist()
    assert [fingerprint(q) for q in m["y"]]==train.y_sha.tolist()
    raw,new,_=numeric_inputs()
    labels,_=numeric_targets()
    new_x={fingerprint(q) for q in raw["x"]}
    new_y={fingerprint(q) for q in labels["y"]}
    assert not set(train.file)&set(new.file)
    assert not new_x&set(train.x_sha) and not new_y&set(train.y_sha)
    return dict(source_files=train.file.nunique(),source_windows=len(train),current_hold_files=new.file.nunique(),
                current_hold_windows=len(new),exact_full_input_overlap=0,exact_full_target_overlap=0)


def cli_parity():
    raw,m,_=numeric_inputs()
    point,pack=next(development(Support()))
    assert point=="strong"
    h=raw["predictions"]["spatial_history"]
    n=raw["predictions"]["native"]
    selector=slice(1,2)
    packets={
        "signed_recurrent":dict(observed=raw["x"][selector],rate=torch.as_tensor(m.rate.to_numpy()[selector]),
                                history=h[selector],native=n[selector],anchor=pack["center"][selector].cpu()),
        "history_nonrecurrent":dict(observed=raw["x"][selector],rate=torch.as_tensor(m.rate.to_numpy()[selector]),
                                    history=h[selector],history_center=h[selector]),
    }
    r=pd.read_csv(OUT/"scores"/"42"/"numeric_strong"/"leads.csv.gz")
    rows=[]
    for model,q in packets.items():
        weights=OUT/"fits"/"42"/model/"step384.pt"
        with tempfile.TemporaryDirectory(prefix="dipred-full-spatial-issue-") as temp:
            inpt=Path(temp)/"issued_fields.pt"
            out=Path(temp)/"prediction.pt"
            torch.save(q,inpt)
            call=[sys.executable,str(HERE/"issue_full_field.py"),str(inpt),str(weights),str(out),
                  "--arm",model,"--input-sha",filestamp(inpt)]
            subprocess.run(call,check=True)
            v=torch.load(out,map_location="cpu",weights_only=True)
        assert v["extra_native_denoises"]==0 and v["weights"]==filestamp(weights)
        obs=m.iloc[1]
        target=r[r.arm.eq(model)&r.checkpoint.eq(384)&r.file.eq(obs.file)&r.rate.eq(obs.rate)&r.origin.eq(obs.origin)]
        a=risk(v["point"]-pack["truth"][selector].cpu()).numpy().reshape(-1)
        b=target.sort_values("lead").mse.to_numpy()
        np.testing.assert_allclose(a,b,rtol=4e-5,atol=1e-7)
        w=torch.load(weights,map_location="cpu",weights_only=True)
        issue(q,w,model)
        spent=[]
        for _ in range(10):
            torch.cuda.synchronize()
            start=perf_counter()
            issue(q,w,model)
            torch.cuda.synchronize()
            spent.append((perf_counter()-start)*1e3)
        rows.append(dict(arm=model,lead_parity_max_mse_error=float(np.max(abs(a-b))),
                         cached_field_single_window_ms=float(np.median(spent)),
                         native_input_provided="native" in q))
    return rows


def plots():
    f=OUT/"figures"
    trusted(f,"curves.csv")
    t=pd.read_csv(f/"curves.csv")
    assert t.groupby(["scope","checkpoint","rate","arm"]).lead.nunique().eq(20).all()
    images=list(f.glob("*.png"))
    assert len(images)==24
    for p in images:
        with Image.open(p) as im:
            assert im.size==(1500,600)
    return len(images)


def run():
    setup()
    torch.set_num_threads(4)
    fits=check_receipts()
    figures=plots()
    lineage=content_lineage()
    result=dict(seeds=list(SEEDS),matched_heads=fits,optimizer_updates=fits*STEPS[-1],
                trainable_parameters=sum(x.numel() for x in SpatialCorrector().parameters()),
                figures=figures,lineage=lineage,target_free_issue=cli_parity(),
                new_native_denoises=0,new_confirmation_opened=0,
                scripts={f:filestamp(HERE/f) for f in ("train_full_field.py","field_data.py","spatial_model.py",
                    "compare_full_field.py","native_access.py","decompose_field_gain.py","state_credit.py",
                    "issue_full_field.py","verify_full_field.py")})
    (HERE/"verification.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
