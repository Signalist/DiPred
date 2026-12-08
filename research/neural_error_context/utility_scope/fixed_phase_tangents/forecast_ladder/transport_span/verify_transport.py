"""Verify the learned transport and frozen phase complementarity replay."""

import json

from PIL import Image
import numpy as np
import pandas as pd
import torch

from fit_phase import trusted
from run_phase import SEEDS
from stage_refinement_fields import filestamp
from span_model import ARMS, STEPS
from fit_phase_transport_span import HERE, OUT
from replay_lead_phase_complement import OUT as COMPLEMENT


def exhaustive(root):
    notes=list(root.rglob("receipt.json"))
    for file in notes:
        d=json.loads(file.read_text())
        assert not d["new_native_denoises"] and not d["new_confirmation_opened"]
        for name,h in d["products"].items():
            assert filestamp(file.parent/name)==h,(file,name)
    return notes


def run():
    notes=exhaustive(OUT)
    assert len(notes)==54
    total=0
    weights=set()
    recovered=0
    counts={}
    for s in SEEDS:
        for j in range(4):
            root=OUT/str(s)/str(j)
            r=trusted(root,"leads.csv.gz")
            assert r["code"]==filestamp(HERE/"fit_phase_transport_span.py")
            assert not set(r["held_groups"])&set(r["training_groups"])
            recovered+=int(r["recovered_training"])
            y=pd.read_csv(root/"leads.csv.gz")
            counts[s]=counts.get(s,0)+len(y[y.arm.eq("two_band_scale")])//20
            assert y.groupby(["file","input_sha256","arm","checkpoint"]).lead.nunique().eq(20).all()
            for arm in ARMS:
                loc=root/arm
                info=trusted(loc,"train.csv")
                record=pd.read_csv(loc/"train.csv")
                assert record["update"].tolist()==list(range(1,STEPS[-1]+1))
                assert np.isfinite(record).all().all()
                assert record.energy.iloc[0]==0 and record.grad.iloc[1]>0
                total+=info["updates"]
                for k in STEPS:
                    q=torch.load(loc/f"step{k}.pt",map_location="cpu",weights_only=True)
                    weights.add(sum(x.numel() for x in q["model"].values()))
    assert len(weights)==1 and counts=={s:96 for s in SEEDS}
    p=OUT/"poitiers"
    old=trusted(p/"score","leads.csv.gz")
    assert not json.loads((p/"receipt.json").read_text())["future_labels_used"]
    assert old["issue"]==filestamp(p/"receipt.json")
    score=pd.read_csv(p/"score"/"leads.csv.gz")
    assert len(score)==35*20*len(SEEDS)*(len(ARMS)*len(STEPS)+2)
    assert score.groupby(["file","origin","seed","arm","checkpoint"]).lead.nunique().eq(20).all()
    trial=pd.read_csv(p/"score"/"oracle.csv.gz")
    assert (trial.oracle_mse<=trial.reference+1e-9).all()
    imgs=list((OUT/"figures").glob("*.png"))
    assert len(imgs)==10 and all(Image.open(z).size==(1500,600) for z in imgs)
    curves=pd.read_csv(OUT/"figures"/"curves.csv")
    assert curves.groupby(["scope","rate","arm"]).lead.nunique().eq(20).all()
    c=exhaustive(COMPLEMENT)
    assert len(c)==15
    for s in SEEDS:
        for j in range(4):
            z=trusted(COMPLEMENT/str(s)/str(j),"leads.csv.gz")
            assert z["code"]==filestamp(HERE/"replay_lead_phase_complement.py")
    spot=COMPLEMENT/"poitiers"
    opened=json.loads((spot/"receipt.json").read_text())
    scored=trusted(spot/"score","leads.csv.gz")
    assert not opened["opened"] and scored["issued"]==filestamp(spot/"receipt.json")
    leaves=pd.read_csv(spot/"score"/"leads.csv.gz")
    assert len(leaves)==35*len(SEEDS)*len(ARMS)*20
    assert leaves.groupby(["file","origin","arm","seed"]).lead.nunique().eq(20).all()
    info=dict(models=len(SEEDS)*4*len(ARMS),matched_parameters=next(iter(weights)),
              optimizer_updates=total,linear_models=len(SEEDS)*4,checkpoints=len(SEEDS)*4*len(ARMS)*len(STEPS),
              source_folds=4,seeds=list(SEEDS),verified_transport_receipts=len(notes),
              recovered_training_folds=recovered,verified_complement_receipts=len(c),
              held_windows_per_seed=96,old_masked_windows=35,lead_figures=len(imgs),
              new_native_denoises=0,new_confirmation_opened=0,
              scripts={k:filestamp(HERE/k) for k in ("span_model.py","fit_phase_transport_span.py",
                       "score_transport.py","replay_lead_phase_complement.py","verify_transport.py")})
    (HERE/"verification.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    print(json.dumps(info,sort_keys=True))


if __name__=="__main__":
    run()
