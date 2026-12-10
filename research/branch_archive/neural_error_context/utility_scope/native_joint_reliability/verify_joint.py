"""Check the archive recovery, matched fits and twenty-lead physical invariants."""

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from joint_data import CENTRES, HERE, MODES
from kinematics_data import digest
from score_directions import IDS


def read(path):
    return json.loads(path.read_text())


def verify_replays():
    count = 0
    cadence = HERE.parent / "cadence_train"
    for role in ("sim_fit", "sim_validation"):
        meta = read(HERE / f"{role}_replayed_stages.json")
        trace = HERE / f"{role}_replayed_physical.csv.gz"
        issue = cadence / f"{role}_physical_receipt.csv.gz"
        assert digest(trace) == meta["hashes"]
        assert digest(issue) == meta["identity"]["paired_receipt"]
        recovered = pd.read_csv(trace)
        old = pd.read_csv(issue)
        assert len(recovered) == len(old) == meta["rows"]
        assert recovered[["x_sha", "native_sha"]].equals(old[["x_sha", "native_sha"]])
        assert recovered.denoises.eq(4).all()
        assert meta["independent_trajectories_added"] == 0 and meta["issued_output_is_bitwise_equal"]
        count += meta["offline_denoises"]
    assert count == 5376


def verify_weights(root, seeds):
    score = read(root / "scores.json")
    assert score["code"] == digest(HERE / "score_joint.py")
    assert score["new_native_calls"] == 0
    for s in seeds:
        notes = []
        for arm in MODES:
            p = root / str(s) / f"{arm}.pt"
            meta = read(p.with_suffix(".json"))
            assert digest(p) == meta["weight"] == score["weights"][f"{s}_{arm}"]
            assert meta["windows"] == 2199 and meta["updates"] == 900
            assert not meta["validation_used"] and meta["new_native_calls"] == 0
            curve = pd.read_csv(p.with_name(f"{arm}_training.csv"))
            assert len(curve) == 900 and curve.coefficient_rms.iloc[0] == 0
            assert curve.temporal_gradient.iloc[1:6].max() > 0
            notes.append(meta)
        for key in ("sample_hash", "trainable", "frozen_loss_scale"):
            assert len({m[key] for m in notes}) == 1
    return score


def verify_score(root, seeds):
    score = verify_weights(root, seeds)
    dense = pd.read_csv(root / "physical_leads.csv.gz", low_memory=False)
    keys = IDS + ["centre", "arm", "seed"]
    arms = {*MODES, "centre", "joint_reset", "joint_energy_matched"}
    assert set(dense.centre) == set(CENTRES) and set(dense.seed) == set(seeds)
    assert set(dense.arm) == arms and len(dense) == score["rows"] == len(seeds) * 104160
    assert not dense.duplicated(keys + ["lead"]).any()
    hits = dense.groupby(keys).lead
    assert hits.size().eq(20).all() and hits.min().eq(1).all() and hits.max().eq(20).all()
    lhs = dense.mse - dense.lead_energy + 2 * dense.lead_alignment
    base = dense[dense.arm.eq("centre")].set_index(IDS + ["centre", "seed", "lead"]).mse
    aligned = dense.assign(reconstructed=lhs).join(base.rename("centre_mse"), on=IDS + ["centre", "seed", "lead"])
    assert (aligned.reconstructed - aligned.centre_mse).abs().max() < 1e-7
    sets = dense.groupby(IDS + ["centre", "seed", "arm"]).energy.mean()
    assert (sets.xs("joint_energy_matched", level="arm") - sets.xs("frame", level="arm")).abs().max() < 3e-8
    images = list(root.glob("*.png"))
    assert len(images) == 12
    for p in images:
        with Image.open(p) as check:
            assert check.width * 2 == check.height * 5


def verify_competence():
    folder = HERE / "competence"
    receipt = read(folder / "receipt.json")
    assert receipt["code"] == digest(HERE / "competence_probe.py")
    assert receipt["weights"] == digest(folder / "weights.pt")
    assert receipt["native_evaluations_during_fit_and_score"] == 0
    traces = pd.read_csv(folder / "physical_leads.csv.gz", low_memory=False)
    assert len(traces) == 59520 == receipt["rows"]
    assert not traces.duplicated(IDS + ["lead", "arm"]).any()
    assert traces.ordinary_fraction.between(-1e-7, 1 + 1e-7).all()
    spread = traces.pivot(index=IDS + ["lead"], columns="arm", values="mse")
    assert (spread.oracle <= spread.drop(columns="oracle").min(axis=1) + 2e-7).all()
    resolution = HERE / "resolution"
    calibration = read(resolution / "receipt.json")
    assert calibration["code"] == digest(HERE / "competence_resolution.py")
    assert calibration["comparison"] == digest(folder / "physical_leads.csv.gz")
    assert calibration["diagnostic_uses_future"] and calibration["new_native_calls"] == 0
    fields = pd.read_csv(resolution / "physical_leads.csv.gz", low_memory=False)
    assert len(fields) == 29760 == calibration["rows"]
    assert not fields.duplicated(IDS + ["lead", "arm"]).any()
    every = fields[fields.arm.eq("lead_patch")].set_index(IDS + ["lead"]).mse
    assert (spread.oracle - every).abs().max() < 2e-8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    p.add_argument("--seeds", type=int, nargs="+", default=(42,))
    options = p.parse_args()
    verify_replays()
    verify_competence()
    verify_score(options.output, options.seeds)
    issue = pd.read_csv(HERE / "issue_audit.csv")
    info = read(HERE / "issue_audit.json")
    assert issue.denoises.eq(4).all() and len(issue) == 4
    assert issue.max_abs_field_difference.max() < .002
    assert info["later_stage_slot_change_preserves_earlier_decoder_outputs"]
    assert info["time_mismatch_preserves_marginals_within_each_four_lead_band"]
    print("Verified bit-exact paired archive, matched models, quadratic loss, layouts and live one-issue outputs.")


if __name__ == "__main__":
    main()
