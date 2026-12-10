"""Verify optimization, complete physical horizons, cached labels and rendered results."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT.parent/"projected_support"


def leads(path, counts):
    data = pd.read_csv(path/"physical_leads.csv.gz")
    origin = "origin" if path.name == "poitiers" or "boundary" not in data else "boundary"
    key = ["scope","file",origin,"rate","arm","seed","checkpoint"]
    assert not data.duplicated(key+["lead"]).any()
    assert data.groupby(key,dropna=False).lead.nunique().eq(20).all()
    assert set(data.lead) == set(range(1,21))
    assert np.isfinite(data.mse.to_numpy()).all()
    counts["physical_rows"] += len(data)


def check_fits(path, counts):
    root = verify(path)
    config = path/"definition.json"
    assert sha_file(config) == root["definition"]
    identity = read_json(config)
    assert len(root["fits"]) == 3*len(identity["arms"])
    assert root["new_confirmation_opened"] == root["new_native_denoises"] == 0
    native = ROOT.parent/"native_hidden_crosslead"/"captured"/"receipt.json"
    assert sha_file(native) == identity["native"]
    assert not read_json(native)["train_labels_stored"]
    for relative, digest in identity["definitions"].items():
        assert sha_file(ROOT.parent/relative) == digest
    total = 0
    for name,digest in root["fits"].items():
        run = path/name
        assert sha_file(run/"receipt.json") == digest
        fitted = verify(run)
        assert fitted["definition"] == root["definition"]
        assert fitted["updates"] == identity["budget"]
        assert fitted["parameters"] == 12554
        assert fitted["new_confirmation_opened"] == fitted["new_native_denoises"] == 0
        log = pd.read_csv(run/"train.csv")
        valid = pd.read_csv(run/"validation.csv")
        assert np.isfinite(log.to_numpy()).all()
        assert set(valid.step) == set(identity["steps"])
        assert log.step.tolist() == list(range(1,fitted["updates"]+1))
        assert log.action_energy.iloc[0] == 0 and log.head_grad.iloc[0] > 0
        assert (log[["head_grad","query_grad","support_grad"]].iloc[1] > 0).all()
        counts["receipts"] += 1
        total += fitted["updates"]
    assert total == root["updates"]
    counts["updates"] += total
    counts["receipts"] += 1
    leads(path,counts)


def score(path, counts, code):
    summary = verify(path)
    assert summary["code"] == sha_file(code)
    for relative, digest in summary.get("sources",{}).items():
        assert sha_file(ROOT.parent/relative/"receipt.json") == digest
    assert summary["new_confirmation_opened"] == summary["new_native_denoises"] == 0
    counts["receipts"] += 1
    if "curves.csv" in summary["products"]:
        data = pd.read_csv(path/"curves.csv")
        pictures = sorted(path.glob("*.png"))
        assert pictures and all(p.name in summary["products"] for p in pictures)
        for picture in pictures:
            with Image.open(picture) as img:
                assert img.size == (1500,600)
        if "scope" in data:
            assert data.groupby(["scope","rate"]).lead.nunique().eq(20).all()
            assert len(pictures) == 2*len(data[["scope","rate"]].drop_duplicates())
        else:
            assert data.lead.tolist() == list(range(1,21)) and len(pictures) == 2
        counts["figures"] += len(pictures)


def online(path, counts, issuer_hash_key, file):
    proof = verify(path)
    assert sha_file(file) == proof["forecaster"][issuer_hash_key]
    assert proof["native_stages"] == [99,66,33,0] and proof["new_native_denoises"] == 8
    assert proof["future_labels_read"] == proof["new_confirmation_opened"] == 0
    values = pd.read_csv(path/"windows.csv")
    assert set(values.rate) == {1,2} and values.rms_delta_m_s.max() < 2e-4
    counts["receipts"] += 1
    counts["native_denoises"] += 8


if __name__ == "__main__":
    counts = dict(receipts=0,updates=0,physical_rows=0,figures=0,native_denoises=0)
    for source in (SUPPORT/"fit", ROOT/"fine_fit", ROOT/"coverage",
                   *(ROOT/"repeated"/key for key in ("7_480","109_480","42_960"))):
        check_fits(source,counts)
    bound = ROOT/"ceiling"
    ceiling = verify(bound)
    assert ceiling["truth_assisted"] and ceiling["updates"] == ceiling["new_native_denoises"] == 0
    assert ceiling["definition"] == sha_file(bound/"definition.json")
    check = pd.read_csv(bound/"convergence.csv.gz")
    assert check[["original","fine","free"]].max().max() < .004
    counts["receipts"] += 1
    leads(bound,counts)
    for report,code in (
        (SUPPORT/"score", SUPPORT/"score_projected_support.py"),
        *((ROOT/f"score_{mode}",ROOT/"score_decoder.py") for mode in ("ceiling","fine")),
        *((ROOT/f"score_{mode}",ROOT/"score_fine_repeat.py") for mode in ("repeat","budget")),
        (ROOT/"score_coverage", ROOT/"score_fine_coverage.py"),
        (ROOT/"facility"/"poitiers", ROOT/"replay_fine_poitiers.py"),
    ):
        score(report,counts,code)
    facility = ROOT/"facility"/"poitiers"
    assert read_json(facility/"issue.json")["future_labels_read"] == 0
    leads(facility,counts)
    online(SUPPORT/"online"/"measured_42_projected_480",counts,"support_issuer",SUPPORT/"issue_projected_support.py")
    online(ROOT/"online"/"measured_42_fine_actual_480",counts,"fine_query_issuer",ROOT/"issue_fine_query.py")
    print(counts,flush=True)
