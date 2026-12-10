"""Audit repeated signed-read access, source exclusions, and locked forecast products."""

import json

from PIL import Image
import numpy as np
import pandas as pd
import torch

from phase_state import STEPS
from stage_refinement_fields import filestamp

from persistent_model import ARMS, LINEAR
from run_persistent import HERE, OUT, SEEDS
from transfer_bridge import OUT as TRANSFER


def run():
    receipts=list(OUT.rglob("receipt.json"))
    for path in receipts:
        note=json.loads(path.read_text())
        assert not note["new_native_denoises"] and not note["new_confirmation_opened"]
        for key,v in note["products"].items():
            assert filestamp(path.parent/key)==v, (path,key)
    source=set()
    n=0
    params=set()
    updates=0
    for s in SEEDS:
        for j in range(4):
            root=OUT/str(s)/str(j)
            note=json.loads((root/"receipt.json").read_text())
            assert note["source_code"]==filestamp(HERE/"run_persistent.py")
            assert note["model_code"]==filestamp(HERE/"persistent_model.py")
            assert not set(note["source_groups"])&set(note["held_groups"])
            source.update(note["source_files"])
            p=pd.read_csv(root/"held_leads.csv.gz")
            assert p.groupby(["file","input_sha256","arm","checkpoint"]).lead.nunique().eq(20).all()
            n+=p[p.arm.eq("two_band_scale")].shape[0]//20
            heads=torch.load(root/"linear_fit.pt",map_location="cpu",weights_only=True)
            assert set(heads)==set(LINEAR)
            for name in ARMS:
                d=root/name
                assert note["children"][name]==filestamp(d/"receipt.json")
                m=json.loads((d/"receipt.json").read_text())
                x=pd.read_csv(d/"train.csv")
                assert len(x)==STEPS[-1] and not x.correction_energy.iloc[0]
                assert np.isfinite(x).all().all() and x.context_gradient_norm.iloc[1]>0 and x.support_gradient_norm.iloc[1]>0
                updates+=len(x)
                for step in STEPS:
                    q=torch.load(d/f"step{step}.pt",map_location="cpu",weights_only=True)
                    params.add(sum(v.numel() for v in q.values()))
                assert params=={m["parameters"]}
    assert n==96*3 and len(source)==15
    p=OUT/"poitiers"
    issue=json.loads((p/"receipt.json").read_text())
    scored=json.loads((p/"score"/"receipt.json").read_text())
    assert not issue["labels_read"] and scored["issue"]==filestamp(p/"receipt.json")
    assert filestamp(p/"held_leads.csv.gz")==scored["point_table"]
    a=pd.read_csv(p/"held_leads.csv.gz")
    assert a.groupby(["file","origin","arm","seed","checkpoint"]).lead.nunique().eq(20).all()
    assert len(a)==35*20*len(SEEDS)*(len(ARMS)*len(STEPS)+len(LINEAR)+1)
    figs=list((OUT/"figures").glob("*.png"))
    assert len(figs)==10 and all(Image.open(g).size==(1500,600) for g in figs)
    e=pd.read_csv(OUT/"figures"/"curves.csv")
    assert e.groupby(["scope","rate","arm"]).lead.nunique().eq(20).all()
    for root in (OUT/"comparison").iterdir():
        q=pd.read_csv(root/"support_rms.csv")
        assert q.groupby("arm").lead.nunique().eq(20).all()
    bridge_notes=list(TRANSFER.rglob("receipt.json"))
    for path in bridge_notes:
        note=json.loads(path.read_text())
        assert not note["new_native_denoises"] and not note["new_confirmation_opened"]
        for key,v in note["products"].items():
            assert filestamp(path.parent/key)==v, (path,key)
    prior=TRANSFER/"poitiers"
    issue=json.loads((prior/"receipt.json").read_text())
    score=json.loads((prior/"scored"/"receipt.json").read_text())
    assert issue["not_opened"] and score["lock_sha"]==filestamp(prior/"receipt.json")
    assert score["scoring_code"]==filestamp(HERE/"transfer_bridge.py")
    b=pd.read_csv(prior/"scored"/"paired_leads.csv.gz")
    n_=b.groupby(["file","origin","seed","task","variant"]).lead.nunique()
    assert n_.xs("short",level="task").eq(4).all() and n_.xs("future",level="task").eq(20).all()
    assert len(b)==35*24*len(SEEDS)*2
    m=pd.read_csv(TRANSFER/"ray_budget"/"paired_leads.csv.gz")
    assert (m.matched_signed<=m.matched_positive+1e-10).all()
    assert m.groupby(["scope","variant"]).lead.nunique().eq(20).all()
    assert Image.open(TRANSFER/"figures"/"short_to_future.png").size==(1500,600)
    horizon=HERE/"same_horizon"
    horizon_notes=list(horizon.rglob("receipt.json"))
    assert len(horizon_notes)==16
    for path in horizon_notes:
        note=json.loads(path.read_text())
        assert not note["new_native_denoises"] and not note["new_confirmation_opened"]
        for key,v in note["products"].items():
            assert filestamp(path.parent/key)==v, (path,key)
    checkpoint=json.loads((horizon/"poitiers"/"receipt.json").read_text())
    check=json.loads((horizon/"poitiers"/"score"/"receipt.json").read_text())
    assert not checkpoint["labels_used"] and check["issue"]==filestamp(horizon/"poitiers"/"receipt.json")
    version=json.loads((horizon/"assessment"/"receipt.json").read_text())
    assert version["code"]==filestamp(HERE/"verify_same_horizon.py")
    gap=pd.read_csv(horizon/"assessment"/"paired_gap.csv")
    assert len(gap)==3 and gap.scope.nunique()==3
    record=dict(seeds=list(SEEDS),source_folds=4,source_originals=len(source),held_windows_per_seed=96,old_masked_windows=35,
                optimizer_updates=updates,models=48,linear_probes=36,parameters=next(iter(params)),checkpoints=144,
                expected_figures=len(figs),receipts_checked=len(receipts),bridge_receipts_checked=len(bridge_notes),same_horizon_receipts_checked=len(horizon_notes),
                bridge_denoises=0,new_native_denoises=0,new_confirmation_opened=0,
                code={k:filestamp(HERE/k) for k in ("persistent_model.py","run_persistent.py","score_persistent.py","verify_persistent.py",
                    "transfer_bridge.py","score_transfer.py","render_transfer.py","ray_budget.py",
                    "same_horizon.py","verify_same_horizon.py")})
    (HERE/"verification.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(json.dumps(record,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
