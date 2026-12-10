"""Validate stage identities, paired forecasts, receipts and single-trajectory issuance."""

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from diagonal_model import ARMS
from fit_diagonal_correction import ROOT
from fit_horizon_state import verify
from fit_query_controls import MODES
from fit_source_risk import MODES as RISK_ARMS, POLICIES
from fit_subspaces import MODES as SUBSPACE_ARMS
from run_innovations import read_json


def check_fit(name, arms, trained):
    folder = ROOT / name
    r = verify(folder)
    assert r["updates"] == trained*len(arms)*3
    definition = folder / "definition.json"
    assert r["definition"] == sha_file(definition)
    spec = read_json(definition)
    if isinstance(spec["code"], dict):
        for name, value in spec["code"].items():
            assert sha_file(ROOT / name) == value
    for i in range(3):
        for name in arms:
            key = f"{i}/{name}"
            path = folder / key
            assert r["fits"][key] == sha_file(path / "receipt.json")
            fit = verify(path)
            assert fit["updates"] == trained and fit["definition"] == r["definition"]
            assert fit["new_native_denoises"] == fit["new_confirmation_opened"] == 0
            if name.startswith("measured_"):
                assert fit["nonzero_supervision"]*2 == fit["examples"]
            if name.startswith("fractional_"):
                assert fit["nonzero_supervision"] == fit["examples"]
            trace = pd.read_csv(path / "train.csv")
            assert trace.step.tolist() == list(range(1, trained+1)) and np.isfinite(trace).all().all()
    raw = pd.read_csv(folder / "physical_leads.csv.gz")
    location = ["scope", "file", "rate", "boundary", "arm", "checkpoint"]
    if "fold" in raw:
        location += ["fold"]
    assert raw.groupby(location).lead.nunique().eq(20).all()
    return r["updates"]


def check_auxiliary():
    root = ROOT / "auxiliary"
    r = verify(root)
    assert r["updates"] == 960
    for fold in range(3):
        sub = root / str(fold)
        assert r["fits"][str(fold)] == sha_file(sub / "receipt.json")
        assert verify(sub)["updates"] == 320
    scores = pd.read_csv(root / "observed_scores.csv")
    keys = ["scope", "fold", "file", "rate", "boundary"]
    assert scores.groupby(keys).size().eq(9).all()


def figure_sets():
    for name in ("score_42", "score_controls", "score_replication", "score_subspaces"):
        root = ROOT / name
        verify(root)
        table = pd.read_csv(root / "curves.csv")
        assert table.groupby(["scope", "rate"]).lead.nunique().eq(20).all()
        assert table.notna().all().all()
        pictures = list(root.glob("*.png"))
        assert len(pictures) == 20 and all(Image.open(f).size == (1500, 600) for f in pictures)


def run():
    check_auxiliary()
    jobs = [("corrector/42", ARMS), ("query_controls", MODES), ("subspaces", SUBSPACE_ARMS),
            ("source_risk", tuple(f"{x}_{m}" for x in POLICIES for m in RISK_ARMS)),
            *((f"replication/{seed}", (ARMS[0], ARMS[3], *MODES)) for seed in (7, 109))]
    count = sum(check_fit(name, arms, 480) for name, arms in jobs)
    assert count == 28800
    for stage in ("component_diagnostics", "subspace_composition", "old_facility"):
        receipt = verify(ROOT / stage)
        assert receipt["new_native_denoises"] == receipt["new_confirmation_opened"] == 0
    assert read_json(ROOT / "old_facility" / "issue.json")["future_labels_read"] == 0
    source = ROOT / "online" / "measured_42_diagonal_signed_480"
    live = verify(source)
    assert live["forecaster"]["diagonal_issuer"] == sha_file(ROOT / "issue_diagonal.py")
    assert live["native_stages"] == [99, 66, 33, 0] and live["new_native_denoises"] == 8
    assert live["future_labels_read"] == live["new_confirmation_opened"] == 0
    windows = pd.read_csv(source / "windows.csv")
    assert set(windows.rate) == {1, 2} and windows.rms_delta_m_s.max() < 4e-6
    figure_sets()
    print(f"{count:,} matched real forecast updates, 960 existing auxiliary updates, and 80 full lead charts verified")
    print("Two single-trajectory issues, zero future reads, and sealed confirmation verified")


if __name__ == "__main__":
    run()
