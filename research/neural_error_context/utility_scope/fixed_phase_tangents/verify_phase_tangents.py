"""Check stored source-group exclusions, physical grids and point/target separation."""

import json

from PIL import Image
import pandas as pd

from phase_basis import ARMS, MODES, RANK
from run_phase import HERE, OUT, SEEDS
from stage_refinement_fields import filestamp


def run():
    notes = list(OUT.rglob("receipt.json"))
    assert len(notes)==18
    for path in notes:
        r = json.loads(path.read_text())
        assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
        for name,h in r["products"].items():
            assert filestamp(path.parent/name)==h, (name,path)
    rows = []
    for seed in SEEDS:
        for j in range(4):
            p = OUT/str(seed)/str(j)
            r = json.loads((p/"receipt.json").read_text())
            t = pd.read_csv(p/"held_leads.csv.gz")
            assert set(t.group)<=set(r["excluded_groups"])
            assert not set(r["source_files"])&set(t.file)
            assert r["code"]==filestamp(HERE/"run_phase.py") and r["basis_code"]==filestamp(HERE/"phase_basis.py")
            q = pd.read_csv(p/"held_oracle.csv.gz")
            assert set(q.basis)==set(MODES) and q.improvement.min()>-1e-10
            assert q.groupby(["file","input_sha256","basis"]).lead.nunique().eq(20).all()
            rows.append(r)
    loc = OUT/"poitiers"
    issue = json.loads((loc/"receipt.json").read_text())
    truth = json.loads((loc/"score"/"receipt.json").read_text())
    assert not issue["target_opened"] and truth["locked_issue"]==filestamp(loc/"receipt.json")
    for name,h in truth["tables"].items():
        assert filestamp(loc/name)==h
    fit_counts = [sum(r["held_windows"] for r in rows if r["seed"]==seed) for seed in SEEDS]
    assert fit_counts==[96]*3
    folds = [len(r["source_files"]) for r in rows]
    a = pd.read_csv(OUT/"poitiers"/"held_leads.csv.gz")
    assert a.groupby(["file","origin","seed","arm"]).lead.nunique().eq(20).all()
    assert a.query('arm=="phase_signed"').shape[0]==35*20*3
    imgs = list((OUT/"figures").glob("*.png"))
    curves = pd.read_csv(OUT/"figures"/"curves.csv")
    assert len(imgs)==10 and all(Image.open(p).size==(1500,600) for p in imgs)
    assert curves.groupby(["scope","rate","arm"]).lead.nunique().eq(20).all()
    check = dict(rank=RANK,legal_trained_coefficient_probes=len(rows)*len(ARMS),optimizer_updates=0,
                 reported_development_originals=len(set(x for r in rows for x in r["source_files"])),
                 smallest_train_original_count=min(folds),held_windows_per_seed=96,old_poitiers_windows=35,
                 new_native_denoises=0,new_confirmation_opened=0,
                 verified_receipts=len(notes),figures=len(imgs),
                 code={name:filestamp(HERE/name) for name in ("phase_basis.py","run_phase.py","score_phase_tangents.py",
                     "verify_phase_tangents.py")})
    (HERE/"verification.json").write_text(json.dumps(check,indent=2,sort_keys=True)+"\n")
    print(json.dumps(check,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
