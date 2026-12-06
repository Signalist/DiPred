"""Verify saved physical traces, selection identities, checkpoints and issue boundaries."""

import json

import pandas as pd
import torch
from PIL import Image

from history_basis import HERE
from kinematics_data import digest
from score_directions import IDS


def load(path):
    return json.loads(path.read_text())


def verify_rows(path, count, grouping):
    data = pd.read_csv(path, low_memory=False)
    assert len(data) == count
    assert not data.duplicated(grouping + ["lead"]).any()
    groups = data.groupby(grouping).lead
    assert groups.count().eq(20).all() and groups.min().eq(1).all() and groups.max().eq(20).all()
    assert data.mse.ge(0).all() and data.mse.notna().all()
    return data


def verify_training():
    notices = []
    for root in ("screen", "repeat"):
        fits = sorted((HERE / root).glob("gap*/*/pipeline.json"))
        assert len(fits) == (24 if root == "screen" else 32)
        for path in fits:
            note, fit = load(path), load(path.with_name("prefix.json"))
            selection = path.parent.parent / "selection.json"
            assert note["selection"] == digest(selection)
            assert note["weight"] == fit["weights"] == digest(path.with_name("prefix.pt"))
            split = load(selection)
            assert (fit["fit_windows"], fit["val_windows"], fit["steps"]) == (2087, 356, 900)
            assert split["query_outside_fit_and_selection"] and len(split["query_files"]) == 2
            assert note["issue_uses_backbone"] == (note["arm"] != "history_query")
            assert note["new_native_evaluations"] == 0
            trace = pd.read_csv(path.with_name("prefix_training.csv"))
            assert len(trace) == 901 and trace.coefficient.iloc[0] == 0.
            assert trace.transition_gradient.iloc[1:6].max() > 0
            notices.append((root, path.parent.parent.name, note["seed"], fit["sampler"]))
    assert pd.DataFrame(notices).groupby([0, 1, 2])[3].nunique().eq(1).all()
    for root, total in (("learned_action", 9), ("learned_action_repeat", 6), ("strong_base_learning", 2)):
        groups = []
        for model in sorted((HERE / root).glob("*_*/*.pt")):
            info = load(model.with_suffix(".json"))
            assert info["weight"] == digest(model) and info["total_updates"] == 900
            assert info["native_evaluations_in_training"] == 0
            assert torch.load(model, map_location="cpu")["params"] == 21819
            curve = pd.read_csv(model.with_name(model.stem + "_training.csv"))
            assert len(curve) == 901 and curve.coefficient.iloc[0] == 0
            assert curve.transition_gradient.iloc[1:6].max() > 0
            groups.append((model.parent.name, info["sampled_indices_sha"]))
        assert len(groups) == total
        assert pd.DataFrame(groups).groupby(0)[1].nunique().eq(1).all()


def main():
    assert verify_rows(HERE / "screen/physical_leads.csv.gz", 60800,
                       IDS + ["fold", "design", "seed", "arm"]).seed.nunique() == 1
    assert set(verify_rows(HERE / "repeat/physical_leads.csv.gz", 97280,
                           IDS + ["fold", "design", "seed", "arm"]).seed) == {7, 109}
    verify_rows(HERE / "action_space/physical_leads.csv.gz", 12400, IDS + ["arm"])
    verify_rows(HERE / "learned_action/physical_leads.csv.gz", 41920, IDS + ["scope", "seed", "arm"])
    verify_rows(HERE / "learned_action_repeat/physical_leads.csv.gz", 59520, IDS + ["scope", "seed", "arm"])
    isolated = pd.read_csv(HERE / "learned_action/third_isolation_leads.csv.gz")
    assert len(isolated) == 11040 and (isolated.oracle_third <= isolated.deployed + 1e-8).all()
    assert (isolated.deployed - isolated.drop_third - isolated.third_energy + 2 * isolated.third_dot).abs().max() < 1e-8
    verify_rows(HERE / "strong_base_bridge/physical_leads.csv.gz", 9920, IDS + ["arm"])
    verify_rows(HERE / "strong_base_learning/physical_leads.csv.gz", 22320, IDS + ["arm"])
    verify_training()
    for p in ("issue_audit.csv", "learned_action/issue_audit.csv"):
        receipt = pd.read_csv(HERE / p)
        assert list(receipt.denoises) == [0, 4, 4]
        assert receipt.maximum_field_difference.max() < .001 and receipt.maximum_field_difference.iloc[0] == 0
    strong = pd.read_csv(HERE / "strong_base_learning/issue_audit.csv")
    assert strong.denoises.eq(4).all() and len(strong) == 2
    assert strong.maximum_field_difference.max() < .001
    images = list(HERE.glob("*/*.png"))
    assert len(images) >= 30
    for p in images:
        with Image.open(p) as img:
            assert 2 * img.width == 5 * img.height
    print("Verified 73 checkpoints, complete lead coverage, oracle decomposition, native budgets and 5:2 images.")


if __name__ == "__main__":
    main()
