"""Verify receipt hashes, fold-level matches, and complete 20-frame figures."""

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_dictionary import ARMS, ROOT, STEPS
from fit_horizon_state import verify
from run_innovations import read_json


def check_fits(relative, arms, count, parameters):
    path = ROOT / relative
    summary = verify(path)
    definition = path / "definition.json"
    assert summary["updates"] == count and summary["definition"] == sha_file(definition)
    assert summary["new_native_denoises"] == summary["new_confirmation_opened"] == 0
    for k in (0, 1, 2):
        for arm in arms:
            key = f"{k}/{arm}"
            fit = path / key
            assert sha_file(fit / "receipt.json") == summary["fits"][key]
            receipt = verify(fit)
            assert receipt["definition"] == sha_file(definition)
            assert receipt["updates"] == 480 and receipt["examples"] == 3840
            assert receipt["parameters"] == parameters
            assert all(f"step{s}.pt" in receipt["products"] for s in STEPS)
            log = pd.read_csv(fit / "train.csv")
            assert log.step.tolist() == list(range(1, 481)) and np.isfinite(log).all().all()
            increment, head = ("rotation_energy", "readout_grad") if "rotation_energy" in log else (
                "displacement_energy", "head_grad")
            assert log.iloc[0][increment] == 0 and log.iloc[0][head] > 0
            assert log.iloc[1].query_grad > 0
            if arm != "amplitude_only":
                assert log.max_patch_energy_drift.max() < 2e-7
    code = read_json(definition)["code"]
    if isinstance(code, dict):
        for name, digest in code.items():
            assert sha_file(ROOT / name) == digest
    else:
        assert code == sha_file(ROOT / "fit_whitened.py")


def check_metric(path, coordinates, members):
    table = pd.read_csv(ROOT / path / "physical_leads.csv.gz")
    assert table.groupby([*coordinates, "arm"]).lead.nunique().eq(20).all()
    assert table.groupby(coordinates).arm.nunique().eq(members).all()
    assert (table.mse >= 0).all()


def check_online(arm, kind, script):
    path = ROOT / "online" / f"measured_42_{arm}_480"
    receipt = verify(path)
    assert receipt["native_stages"] == [99, 66, 33, 0] and receipt["new_native_denoises"] == 8
    assert receipt["future_labels_read"] == receipt["new_confirmation_opened"] == 0
    assert receipt["forecaster"][f"{kind}_issuer"] == sha_file(ROOT / script)
    rows = pd.read_csv(path / "windows.csv")
    assert set(rows.rate) == {1, 2} and rows.rms_delta_m_s.max() < 4e-6


def run():
    from recurrent_rotation import MODES

    check_fits("fits/42", ARMS, 7200, 12638)
    check_fits("whitened", ARMS[:2], 2880, 12638)
    check_fits("recurrent_rotation/42", MODES, 4320, 12896)
    for relative in ("score_42", "oracle_source", "facility", "temporal_diagnostics", "score_recurrence_42"):
        path = ROOT / relative
        receipt = verify(path)
        assert receipt["new_native_denoises"] == receipt["new_confirmation_opened"] == 0
        if isinstance(receipt["code"], dict):
            for name, digest in receipt["code"].items():
                assert sha_file(ROOT / name) == digest
    check_metric("oracle_source", ["scope", "file", "boundary", "rate"], 6)
    check_metric("temporal_diagnostics", ["scope", "file", "boundary", "rate"], 9)
    facility = pd.read_csv(ROOT / "facility" / "physical_leads.csv.gz")
    assert facility.groupby(["file", "boundary", "arm"]).lead.nunique().eq(20).all()
    assert facility.file.nunique() == 5
    assert read_json(ROOT / "facility" / "issue.json")["future_labels_read"] == 0
    for name in ("score_42", "score_recurrence_42"):
        score = ROOT / name
        curves = pd.read_csv(score / "curves.csv")
        for _, trace in curves.groupby(["scope", "rate"]):
            assert sorted(trace.lead) == list(range(1, 21)) and trace.notna().all().all()
        figures = list(score.glob("*.png"))
        assert len(figures) == 20 and all(Image.open(p).size == (1500, 600) for p in figures)
    check_online(ARMS[0], "dictionary", "issue_dictionary.py")
    check_online("recurrent_one", "state", "issue_recurrent_rotation.py")
    print("14,400 real training updates, fold checkpoints and raw metrics verified")
    print("40 full lead charts at 5:2, four single-trajectory audits and sealed confirmation verified")


if __name__ == "__main__":
    run()
