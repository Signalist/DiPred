"""Verify data identity, physical lead coverage, checkpoints, and live sample counts."""

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_clock import ROOT
from fit_horizon_state import verify
from run_innovations import read_json


def physical(path,name,group="scope"):
    raw = pd.read_csv(path/name)
    origin = "origin" if "boundary" not in raw or not raw.boundary.notna().all() else "boundary"
    keys = [group,"file",origin,"rate","arm","checkpoint","seed"]
    if name=="source_hold.csv.gz":
        keys.append("fold")
    assert not raw.duplicated(keys+["lead"]).any()
    assert raw.groupby(keys,dropna=False).lead.nunique().eq(20).all()
    assert set(raw.lead)==set(range(1,21)) and np.isfinite(raw.mse.to_numpy()).all()
    return len(raw)


def training(path,counts,field):
    proof = verify(path)
    stamp = path/"definition.json"
    assert sha_file(stamp)==proof["definition"]
    config = read_json(stamp)
    for name,digest in config["code"].items():
        assert sha_file(ROOT/name)==digest
    assert config["native"]==sha_file(ROOT.parent/"native_hidden_crosslead"/"captured"/"receipt.json")
    updates = 0
    for relative,digest in proof["fits"].items():
        root = path/relative
        assert sha_file(root/"receipt.json")==digest
        actual = verify(root)
        assert actual["definition"]==proof["definition"] and actual["updates"]==480
        assert actual["new_confirmation_opened"]==actual["new_native_denoises"]==0
        assert {f"step{k}.pt" for k in config["steps"]} <= set(actual["products"])
        trace = pd.read_csv(root/"train.csv")
        assert trace.step.tolist()==list(range(1,481)) and np.isfinite(trace.to_numpy()).all()
        if "gate_grad" in trace:
            assert trace.action_energy.iloc[0]==0 and trace.gain_grad.iloc[0]>0 and trace.gate_grad.iloc[1]>0
        elif field=="facility_leads.csv.gz":
            assert (trace.source+trace.facility).eq(8).all()
            assert trace.gradient.iloc[0]>0
        else:
            assert trace.head_grad.iloc[0]>0 and trace.gradient.iloc[1]>0
        updates += actual["updates"]
        counts["receipts"] += 1
    assert updates==proof["updates"]
    counts["updates"] += updates
    counts["receipts"] += 1
    counts["physical_rows"] += physical(path,field)


def score(root,name,counts):
    received = verify(root)
    assert received["code"]==sha_file(ROOT/name)
    for p,digest in received.get("sources",{}).items():
        assert sha_file(ROOT.parent/p/"receipt.json")==digest
    assert received["new_confirmation_opened"]==received["new_native_denoises"]==0
    plots = sorted(root.glob("*.png"))
    for p in plots:
        assert p.name in received["products"]
        with Image.open(p) as fig:
            assert fig.size==(1500,600)
    if plots:
        table = pd.read_csv(root/"curves.csv")
        if "scope" in table:
            assert table.groupby(["scope","rate"]).lead.nunique().eq(20).all()
            assert len(plots)==2*len(table[["scope","rate"]].drop_duplicates())
        else:
            assert table.lead.tolist()==list(range(1,21)) and len(plots)==2
    counts["figures"] += len(plots)
    counts["receipts"] += 1


if __name__=="__main__":
    counts = dict(receipts=0,updates=0,physical_rows=0,figures=0,online_denoises=0)
    training(ROOT/"fits"/"42",counts,"physical_leads.csv.gz")
    training(ROOT/"gain_fits"/"42",counts,"physical_leads.csv.gz")
    training(ROOT/"unseen_fits",counts,"physical_leads.csv.gz")
    training(ROOT/"facility_refit",counts,"facility_leads.csv.gz")
    corpus = pd.read_csv(ROOT/"facility_refit"/"train_originals.csv")
    assert corpus.file.ne(corpus.held_file).all() and corpus.held_file.nunique()==5
    counts["physical_rows"] += physical(ROOT/"facility_refit","source_hold.csv.gz")
    audit = verify(ROOT/"audit")
    assert audit["true_future_used_for_diagnostics"] and audit["new_native_denoises"]==0
    definition = ROOT/"audit"/"definition.json"
    assert audit["definition"]==sha_file(definition)
    assert read_json(definition)["code"]==sha_file(ROOT/"audit_actions.py")
    common = pd.read_csv(ROOT/"audit"/"common_leads.csv.gz")
    assert common.groupby(["scope","file","boundary","clock","arm"]).lead.nunique().eq(10).all()
    counts["receipts"] += 1
    ceiling = ROOT/"facility_ceiling"
    ceiling_result = verify(ceiling)
    assert ceiling_result["code"]==sha_file(ROOT/"facility_direction_ceiling.py")
    assert ceiling_result["truth_assisted"] and ceiling_result["new_native_denoises"]==0
    assert read_json(ceiling/"prefit.json")["future_labels_read"]==0
    defect = pd.read_csv(ceiling/"normal_equation.csv")
    assert defect.quantile(.99).max()<.01
    counts["physical_rows"] += physical(ceiling,"physical_leads.csv.gz")
    counts["receipts"] += 1
    for folder,driver in (("score_clock_42","score_clock_actions.py"),("score_gain_42","score_clock_actions.py"),
                          ("score_unseen","score_unseen.py"),("score_facility","score_facility.py")):
        score(ROOT/folder,driver,counts)
    source = pd.read_csv(ROOT/"score_facility"/"source_paired.csv")
    assert source.scope.nunique()==5 and source.arm.nunique()==3
    replay = ROOT/"facility"/"poitiers"
    score(replay,"replay_clock_actions.py",counts)
    assert read_json(replay/"issue.json")["future_labels_read"]==0
    counts["physical_rows"] += physical(replay,"physical_leads.csv.gz")
    live = ROOT/"online"/"measured_42_intrinsic_clock_480"
    check = verify(live)
    assert check["native_stages"]==[99,66,33,0] and check["new_native_denoises"]==8
    assert check["future_labels_read"]==check["new_confirmation_opened"]==0
    assert check["forecaster"]["action_issuer"]==sha_file(ROOT/"issue_clock_action.py")
    t = pd.read_csv(live/"windows.csv")
    assert set(t.rate)=={1,2} and t.rms_delta_m_s.max()<2e-4
    counts["online_denoises"] += 8
    counts["receipts"] += 1
    print(counts,flush=True)
