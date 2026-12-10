"""Validate registered issue identities and synchronized physical-risk records."""

import json
from pathlib import Path

import pandas as pd

from kinematics_data import digest


HERE = Path(__file__).resolve().parent


def verify():
    collection = json.loads((HERE / "pair_inventory.json").read_text())
    scores = json.loads((HERE / "same_time_receipt.json").read_text())
    assert collection["inventory_sha"] == scores["input_inventory"] == digest(HERE / "pair_inventory.csv")
    assert collection["code"] == digest(HERE / "audit_pairs.py")
    assert scores["code"] == digest(HERE / "score_pairs.py")
    assert scores["native_calls_per_window"] == 4
    assert scores["native_calls"] == 4*collection["verified_windows"] == 96
    assert scores["independent_confirmation_opened"] == collection["additional_independent_files_opened"] == 0
    data = pd.read_csv(HERE / "same_time_leads.csv")
    assert len(data) == scores["physical_rows"] == 1344
    assert data.groupby(["role", "file"]).ngroups == 8
    assert (data.older_lead-data.newer_lead == data["shift"]).all()
    key = ["role","file","predictor","shift"]
    assert not data.duplicated(key + ["newer_lead"]).any()
    for (_, _, _, offset), block in data.groupby(key):
        assert sorted(block.newer_lead) == list(range(1, 21-offset))
    difference = data.old_mse-data.new_mse-2*data.update_alignment+data.update_energy
    assert difference.abs().max() < 2e-8
    comparison = data.pivot(index=["role","file","shift","newer_lead"], columns="predictor", values="update_energy")
    energy_delta = comparison.ordinary_increment_refresh-comparison.ordinary_increment_translation
    assert energy_delta.abs().max() < 2e-9
    print("Matching target times, paired update energies and per-window native budgets verified.")


if __name__ == "__main__":
    verify()
