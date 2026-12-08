"""Audit state checkpoints, source exclusions, training traces, and 20-lead artifacts."""

import json
import math

from PIL import Image
import pandas as pd
import torch

from phase_state import ARMS, STEPS
from stage_refinement_fields import filestamp
from train_phase_state import OUT, HERE, SEEDS


def run():
    receipts=list(OUT.rglob("receipt.json"))
    for p in receipts:
        r=json.loads(p.read_text())
        assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
        for file,h in r["products"].items():
            assert filestamp(p.parent/file)==h, (p,file)
    files=set()
    updates=0
    parameters=set()
    total_windows=0
    for seed in SEEDS:
        for j in range(4):
            home=OUT/str(seed)/str(j)
            r=json.loads((home/"receipt.json").read_text())
            assert r["code"]==filestamp(HERE/"train_phase_state.py")
            assert r["state_code"]==filestamp(HERE/"phase_state.py")
            assert not set(r["source_groups"])&set(r["held_groups"])
            files.update(r["source_files"])
            led=pd.read_csv(home/"held_leads.csv.gz")
            assert set(led.group)==set(r["held_groups"])
            assert led.groupby(["file","input_sha256","arm","checkpoint"]).lead.nunique().eq(20).all()
            total_windows+=led[led.arm.eq("two_band_scale")].shape[0]//20
            for arm in ARMS:
                loc=home/arm
                child=json.loads((loc/"receipt.json").read_text())
                assert r["probes"][arm]==filestamp(loc/"receipt.json")
                w=pd.read_csv(loc/"train.csv")
                assert w["update"].tolist()==list(range(1,STEPS[-1]+1))
                assert w.correction_energy.iloc[0]==0 and w.support_gradient_norm.iloc[1]>0
                assert all(math.isfinite(v) for v in w.drop(columns="update").to_numpy().ravel())
                updates+=len(w)
                for step in STEPS:
                    stored=torch.load(loc/f"step{step}.pt",map_location="cpu",weights_only=True)
                    parameters.add(sum(x.numel() for x in stored.values()))
                assert parameters=={child["parameters"]}
    po=OUT/"poitiers"
    issued=json.loads((po/"receipt.json").read_text())
    scored=json.loads((po/"score"/"receipt.json").read_text())
    assert not issued["labels_read"] and scored["issue"]==filestamp(po/"receipt.json")
    assert filestamp(po/"held_leads.csv.gz")==scored["point_table"]
    p=pd.read_csv(po/"held_leads.csv.gz")
    assert p.groupby(["file","origin","seed","arm","checkpoint"]).lead.nunique().eq(20).all()
    assert len(p)==35*20*len(SEEDS)*len(ARMS)*len(STEPS)
    support=OUT/"support_effect"
    evidence=json.loads((support/"receipt.json").read_text())
    assert not evidence["reads_old_future"] and evidence["code"]==filestamp(HERE/"support_effect.py")
    interventions=pd.read_csv(support/"lead_effects.csv")
    assert len(interventions)==60 and interventions.groupby("scope").lead.nunique().eq(20).all()
    assert interventions[interventions.lead.eq(20)].empty_vs_action_pct.max()<.13
    curves=pd.read_csv(OUT/"figures"/"curves.csv")
    assert curves.groupby(["scope","rate","arm"]).lead.nunique().eq(20).all()
    imgs=list((OUT/"figures").glob("*.png"))
    assert len(imgs)==10 and all(Image.open(p).size==(1500,600) for p in imgs)
    assert total_windows==96*3 and len(files)==15
    details=dict(seeds=list(SEEDS),source_folds=4,source_originals=len(files),checkpoint_updates=list(STEPS),
                 trained_models=len(SEEDS)*4*len(ARMS),saved_checkpoints=len(SEEDS)*4*len(ARMS)*len(STEPS),
                 parameters=next(iter(parameters)),optimizer_updates=updates,held_windows_per_seed=96,
                 old_masked_windows=35,verified_receipts=len(receipts),new_native_denoises=0,
                 new_confirmation_opened=0,figures=len(imgs),
                 source_hashes={name:filestamp(HERE/name) for name in ("phase_state.py","train_phase_state.py",
                                 "score_phase_state.py","verify_phase_state.py","support_effect.py")})
    (HERE/"state_verification.json").write_text(json.dumps(details,indent=2,sort_keys=True)+"\n")
    print(json.dumps(details,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
