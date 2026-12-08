"""Verify all fit and score receipts and the exact physical-time comparison."""

import json

import numpy as np
import pandas as pd
from PIL import Image
import torch

from fit_phase import trusted
from run_phase import SEEDS
from stage_refinement_fields import filestamp

from innovation_packets import HERE
from native_after_history import ASSAY, OUT, PEERS
from numeric_coefficient_calibration import DEST
from score_after_history import POINT_KEYS, SIGNED

SCRIPTS = ("native_after_history.py", "numeric_coefficient_calibration.py",
           "score_after_history.py", "verify_after_history.py", "env.sh")


def checked(path):
    r = json.loads(path.read_text())
    for field in ("new_native_denoises", "new_confirmation_opened"):
        assert r.get(field, 0) == 0
    for name, expected in r["products"].items():
        assert filestamp(path.parent / name) == expected
    return r


def load_points(path, filename="leads.csv.gz"):
    trusted(path, filename)
    p = pd.read_csv(path / filename)
    assert not p.duplicated(POINT_KEYS + ["arm"]).any()
    assert p.groupby(POINT_KEYS[:-1] + ["arm"]).lead.nunique().eq(20).all()
    return p


def parity(q, r, arm, prior_arm):
    p = q[q.arm.eq(arm)].merge(r[r.arm.eq(prior_arm)], on=POINT_KEYS, validate="one_to_one")
    assert len(p) == int(q.arm.eq(arm).sum()) == int(r.arm.eq(prior_arm).sum())
    np.testing.assert_allclose(p.mse_x, p.mse_y, rtol=7e-6, atol=4e-9)


def measured_folds():
    counts = []
    for seed in SEEDS:
        total = 0
        for j in range(4):
            root = OUT / str(seed) / str(j)
            original = ASSAY / str(seed) / str(j)
            a = trusted(original, "leads.csv.gz")
            fact = trusted(root, "fit.pt")
            assert fact["reference"] == filestamp(original / "receipt.json")
            assert fact["source_oof_history"] and fact["source_windows"] == a["source_windows"]
            assert fact["code"] == filestamp(HERE / SCRIPTS[0])
            assert not set(a["source_groups"]) & set(a["held_groups"])
            assert set(torch.load(root / "fit.pt", map_location="cpu", weights_only=True)) == set(PEERS)
            p, old = load_points(root), load_points(original)
            parity(p, old, "frozen", "history_support")
            q = load_points(root, "oracle.csv.gz")
            assert set(q["rank"]) <= {0, 1} and np.isfinite(q.cap).all() and (q.cap >= 0).all()
            assert q.groupby(POINT_KEYS).cap.nunique().eq(1).all()
            total += fact["windows"]
        counts.append(total)
    assert counts == [96] * len(SEEDS)
    return counts


def archived_scoring():
    counts = {}
    for scope, windows in (("poitiers", 35), ("numeric", 52)):
        root = OUT / scope
        original = ASSAY / scope
        issue = checked(root / "receipt.json")
        score = trusted(root / "score", "leads.csv.gz")
        assert not issue["targets_opened"] and issue["based_on"] == filestamp(original / "receipt.json")
        assert score["issued"] == filestamp(root / "receipt.json")
        p = load_points(root / "score")
        parity(p, load_points(original / "score"), "frozen", "history_support")
        q = load_points(root / "score", "oracle.csv.gz")
        assert q.groupby(POINT_KEYS).cap.nunique().eq(1).all()
        assert p.groupby("seed").size().eq(windows * 20 * (1 + len(PEERS))).all()
        counts[scope] = windows
    return counts


def local_calibration():
    result = trusted(DEST, "paired.csv")
    assert result["trained_on_existing_development_trajectory_labels"]
    assert result["code"] == filestamp(HERE / SCRIPTS[1])
    assert result["initial_trial"] == filestamp(OUT / "numeric" / "receipt.json")
    assert result["target"] == trusted(OUT / "numeric" / "score", "leads.csv.gz")["target"]
    frames = []
    reference = load_points(OUT / "numeric" / "score")
    groups = set(reference.group.unique())
    for seed in SEEDS:
        for g in groups:
            loc = DEST / str(seed) / str(g)
            fact = trusted(loc, "fit.pt")
            assert set(fact["training_groups"]) == groups - {g}
            p = load_points(loc)
            assert set(p.group) == {g} and set(p.seed) == {seed}
            active = p[p.arm.eq("frozen")].drop_duplicates(["file", "origin", "rate"])
            assert len(active) == fact["held_windows"]
            assert fact["training_windows"] + fact["held_windows"] == 52
            assert set(torch.load(loc / "fit.pt", map_location="cpu", weights_only=True)) == set(PEERS)
            frames.append(p)
    replay = pd.concat(frames)
    parity(replay, reference, "zero_shot_native_after_history", SIGNED)
    parity(replay, reference, "frozen", "frozen")
    assert len(groups) == 7
    return len(frames)


def figure_check():
    folder = OUT / "figures"
    r = trusted(folder, "curves.csv")
    assert r["code"] == filestamp(HERE / SCRIPTS[2])
    curve = pd.read_csv(folder / "curves.csv")
    assert len(curve[["scope", "rate"]].drop_duplicates()) == 7
    assert curve.groupby(["scope", "rate", "arm"]).lead.apply(lambda v: sorted(v) == list(range(1, 21))).all()
    np.testing.assert_allclose(curve.native_gain_pct, 100*(1-curve.mse/curve.native_mse), rtol=1e-9, atol=1e-9)
    for path in folder.glob("*.png"):
        with Image.open(path) as image:
            assert image.size == (1500, 600)
    assert len(list(folder.glob("*.png"))) == r["figures"] == 14
    return r["figures"]


def run():
    receipts = sorted([*OUT.rglob("receipt.json"), *DEST.rglob("receipt.json")])
    for path in receipts:
        checked(path)
    summary = dict(scripts={name: filestamp(HERE / name) for name in SCRIPTS},
                   receipts=len(receipts), seeds=list(SEEDS), measured_windows_per_seed=measured_folds(),
                   archived_windows_per_seed=archived_scoring(),
                   exact_clock_pairs=json.loads((HERE / "verification.json").read_text())["exact_clock_pairs"],
                   measured_fit_bundles=len(SEEDS)*4, numeric_fit_bundles=local_calibration(),
                   plots=figure_check(), new_native_denoises=0, new_confirmation_opened=0)
    (HERE / "after_history_verification.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    run()
