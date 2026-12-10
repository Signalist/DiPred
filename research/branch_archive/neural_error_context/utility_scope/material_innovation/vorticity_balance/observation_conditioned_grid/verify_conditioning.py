"""Check data, weights, physical leads, charts and single-trajectory receipts."""

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_conditioned import ROOT, PREVIOUS
from fit_horizon_state import verify
from run_innovations import read_json


def leads(path):
    tab = pd.read_csv(path/"physical_leads.csv.gz")
    origin = "boundary" if "boundary" in tab and tab.boundary.notna().all() else "origin"
    keys = ["scope","file",origin,"rate","arm","seed","checkpoint"]
    assert not tab.duplicated(keys+["lead"]).any()
    assert tab.groupby(keys,dropna=False).lead.nunique().eq(20).all()
    assert set(tab.lead) == set(range(1,21)) and np.isfinite(tab.mse.to_numpy()).all()
    return len(tab)


def training(path, counts):
    receipt = verify(path)
    d = path/"definition.json"
    assert sha_file(d) == receipt["definition"]
    conf = read_json(d)
    for name,digest in conf["code"].items():
        assert sha_file(ROOT/name) == digest
    assert sha_file(PREVIOUS/"coverage"/"receipt.json") == conf["source_coverage"]
    native = ROOT.parent/"native_hidden_crosslead"/"captured"/"receipt.json"
    assert conf["native"] == sha_file(native) and not read_json(native)["train_labels_stored"]
    assert len(receipt["fits"]) == 3*len(conf["arms"])
    updates = 0
    for key,expected in receipt["fits"].items():
        p = path/key
        assert sha_file(p/"receipt.json") == expected
        detail = verify(p)
        assert detail["updates"] == 480 and detail["definition"] == receipt["definition"]
        assert detail["new_confirmation_opened"] == detail["new_native_denoises"] == 0
        assert {f"step{k}.pt" for k in conf["steps"]} <= set(detail["products"])
        trace = pd.read_csv(p/"train.csv")
        assert trace.step.tolist() == list(range(1,481))
        assert trace.action_energy.iloc[0] == 0 and np.isfinite(trace.to_numpy()).all()
        if "gate_grad" in trace:
            assert trace.gain_grad.iloc[0] > 0 and trace.gate_grad.iloc[1] > 0
        else:
            assert trace.head_grad.iloc[0] > 0
            assert trace.query_grad.iloc[1] > 0 and trace.support_grad.iloc[1] > 0
        updates += detail["updates"]
        counts["receipts"] += 1
    assert updates == receipt["updates"]
    counts["updates"] += updates
    counts["receipts"] += 1
    counts["physical_rows"] += leads(path)


def score(path, file, counts):
    receipt = verify(path)
    assert receipt["code"] == sha_file(ROOT/file)
    for p,digest in receipt.get("sources",{}).items():
        assert sha_file(ROOT.parent/p/"receipt.json") == digest
    assert receipt["new_confirmation_opened"] == receipt["new_native_denoises"] == 0
    counts["receipts"] += 1
    if "curves.csv" in receipt["products"]:
        t = pd.read_csv(path/"curves.csv")
        images = sorted(path.glob("*.png"))
        assert all(v.name in receipt["products"] for v in images)
        for p in images:
            with Image.open(p) as img:
                assert img.size == (1500,600)
        if "scope" in t:
            assert t.groupby(["scope","rate"]).lead.nunique().eq(20).all()
            assert len(images)==2*len(t[["scope","rate"]].drop_duplicates())
        else:
            assert t.lead.tolist()==list(range(1,21)) and len(images)==2
        counts["figures"] += len(images)


if __name__ == "__main__":
    counts = dict(receipts=0,updates=0,physical_rows=0,figures=0,native_denoises=0)
    for family, names in (("fits",("42","7","109")),("metric_fits",("42",)),("expert_fits",("42","7","109"))):
        for name in names:
            training(ROOT/family/name,counts)
    for name in ("risk_fits","query_fits"):
        training(ROOT/name,counts)
    for name in ("42","42_7_109"):
        score(ROOT/"score"/name,"score_conditioned.py",counts)
    for name in ("metric","risk","experts","experts_42_7_109"):
        score(ROOT/f"score_{name}","score_followups.py",counts)
    score(ROOT/"score_query","score_query.py",counts)
    for name,file in (("poitiers","replay_conditioned_poitiers.py"),("routing","diagnose_poitiers_routing.py")):
        path = ROOT/"facility"/name
        score(path,file,counts)
        assert not read_json(path/"issue.json")["future_labels_read"]
        counts["physical_rows"] += leads(path)
    p = ROOT/"online"/"measured_42_expert_aligned_480"
    audit = verify(p)
    assert audit["native_stages"] == [99,66,33,0] and audit["new_native_denoises"] == 8
    assert audit["future_labels_read"] == audit["new_confirmation_opened"] == 0
    assert sha_file(ROOT/"issue_conditioned.py") == audit["forecaster"]["issuer_code"]
    q = pd.read_csv(p/"windows.csv")
    assert set(q.rate) == {1,2} and q.rms_delta_m_s.max()<2e-4
    counts["native_denoises"] += 8
    counts["receipts"] += 1
    print(counts,flush=True)
