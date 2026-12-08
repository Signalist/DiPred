"""Verify scorer, masked coefficient audit, and one-trajectory issuance receipts."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify
from fit_phase_error import OUT, ROOT
from score_components import checked


def run():
    src = OUT/"42"
    fit = verify(src)
    assert fit["updates"] == 5760 and fit["new_native_denoises"] == fit["new_confirmation_opened"] == 0
    score = ROOT/"score"
    report = verify(score)
    assert report["parameters"] == 21580 and report["code"] == sha_file(ROOT/"score_phase_error.py")
    lead = pd.read_csv(score/"curves.csv")
    assert len(lead) == 200 and all(g.lead.tolist() == list(range(1, 21))
                                   for _, g in lead.groupby(["scope", "rate"]))
    files = list(score.glob("*.png"))
    assert len(files) == 20 and all(Image.open(path).size == (1500, 600) for path in files)
    for name in ("coefficient_diagnostic", "source_derivatives"):
        path = ROOT/name
        note = verify(path)
        assert note["fits"] == sha_file(src/"receipt.json")
        assert note["new_native_denoises"] == note["new_confirmation_opened"] == 0
    raw = checked(ROOT/"coefficient_diagnostic", "per_window.csv.gz")
    assert len(raw) == 388*20*3
    gradient = checked(ROOT/"source_derivatives", "raw.csv")
    assert len(gradient) == 3*16*3*2
    assert set(gradient.checkpoint) == {240, 480}
    online = ROOT/"online/measured_42_phase_paired_480"
    issue = verify(online)
    assert issue["native_stages"] == [99, 66, 33, 0] and issue["new_native_denoises"] == 8
    assert issue["future_labels_read"] == issue["new_confirmation_opened"] == 0
    assert issue["forecaster"]["local_phase_issuer"] == sha_file(ROOT/"issue_phase_error.py")
    errors = pd.read_csv(online/"windows.csv").rms_delta_m_s
    assert len(errors) == 2 and errors.max() < 3.44e-6
    print("Verified 5760 updates, 388 windows, all 20 leads per plot, isolated coefficients and 8 audit denoises.")


if __name__ == "__main__":
    run()
