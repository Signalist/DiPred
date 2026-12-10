"""Verify training provenance, paired frame coverage, and the legal issuance."""

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify
from fit_supervised import ROOT
from run_innovations import read_json
from state_model import ARMS as SUPERVISED
from terminal_state import ARMS as TERMINAL


def fits(relative, arms, parameters):
    path = ROOT / relative
    receipt = verify(path)
    assert receipt["updates"] == 3*480*len(arms)
    definition = path / "definition.json"
    assert sha_file(definition) == receipt["definition"]
    for name, digest in read_json(definition)["code"].items():
        assert sha_file(ROOT / name) == digest
    for fold in range(3):
        for name in arms:
            key = f"{fold}/{name}"
            run = path / key
            assert sha_file(run / "receipt.json") == receipt["fits"][key]
            result = verify(run)
            assert result["definition"] == receipt["definition"] and result["parameters"] == parameters
            assert result["updates"] == 480 and result["examples"] == 3840
            trace = pd.read_csv(run / "train.csv")
            assert trace.step.tolist() == list(range(1, 481)) and np.isfinite(trace).all().all()
            assert trace.head_grad.iloc[0] > 0 if "head_grad" in trace else trace.readout_grad.iloc[0] > 0
    return receipt["updates"]


def lead_data(relative):
    file = ROOT / relative / "physical_leads.csv.gz"
    data = pd.read_csv(file)
    keys = ["scope", "file", "boundary", "rate", "arm", "checkpoint"]
    if "fold" in data:
        keys.append("fold")
    assert data.groupby(keys).lead.nunique().eq(20).all()
    assert (data.mse >= 0).all()


def online(arm, prefix, script):
    source = ROOT / "online" / f"measured_42_{arm}_480"
    receipt = verify(source)
    assert receipt["new_native_denoises"] == 8 and receipt["native_stages"] == [99, 66, 33, 0]
    assert receipt["future_labels_read"] == receipt["new_confirmation_opened"] == 0
    assert receipt["forecaster"][prefix+"_issuer"] == sha_file(ROOT / script)
    measurements = pd.read_csv(source / "windows.csv")
    assert set(measurements.rate) == {1, 2} and measurements.rms_delta_m_s.max() < 4e-6


def run():
    updates = fits("fits/42", SUPERVISED, 15798)+fits("terminal", TERMINAL, 17566)
    for name in ("fits/42", "terminal", "free_increments", "old_facility"):
        lead_data(name)
        receipt = verify(ROOT / name)
        assert receipt["new_native_denoises"] == receipt["new_confirmation_opened"] == 0
    aux = pd.read_csv(ROOT / "terminal" / "same_real_batch.csv")
    assert aux.groupby("arm").step.nunique().eq(160).all()
    donor = pd.read_csv(ROOT / "terminal" / "donors.csv.gz")
    assert (donor.donor_file == donor.file).all() and (donor.donor_boundary != donor.boundary).all()
    assert (donor.target_hash != donor.donor_hash).all()
    for name, script in (("score_42", "score_supervised.py"), ("score_terminal", "score_terminal.py"),
                         ("free_increments", "audit_free_increments.py")):
        path = ROOT / name
        assert sha_file(ROOT / script) == verify(path)["code"]
        curves = pd.read_csv(path / "curves.csv")
        assert curves.groupby(["scope", "rate"]).lead.nunique().eq(20).all() and curves.notna().all().all()
        figures = list(path.glob("*.png"))
        assert len(figures) == 20 and all(Image.open(x).size == (1500, 600) for x in figures)
    assert read_json(ROOT / "old_facility" / "issue.json")["future_labels_read"] == 0
    online("lag_supervised", "supervised", "issue_supervised.py")
    online("free_terminal_aligned", "terminal", "issue_terminal_increment.py")
    print(f"{updates:,} real training updates, 480 real batch diagnostic updates, and four native issues verified")
    print("60 5:2 plots cover all 20 physical leads on the matched panels")


if __name__ == "__main__":
    run()
