"""Verify fitted draw matching, physical energy decomposition and issued budgets."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
from PIL import Image

from kinematics_data import digest
from local_data import HERE, MODES
from score_directions import IDS


def read(path):
    return json.loads(path.read_text())


def weights(root, seeds, receipt):
    baseline = root.name == "screen"
    # The first screen used the training code committed with its original checkpoints.
    old = subprocess.check_output(["git", "show", "2303e64a:./fit_local.py"], cwd=HERE)
    code = hashlib.sha256(old).hexdigest() if baseline else digest(HERE / "fit_local.py")
    for seed in seeds:
        identity, capacity = set(), set()
        for arm in MODES:
            p = root / str(seed) / f"{arm}.pt"
            r = read(p.with_suffix(".json"))
            assert digest(p) == r["weight"] == receipt["weights"][f"{seed}_{arm}"]
            assert r["fit_native_calls"] == 0 and r["sampled_windows"] == 2199
            assert r["updates"] == 900 and not r["selected_with_validation"] and r["code"] == code
            if not baseline:
                assert r["source_balanced"] and r["draw_counts_by_domain"]["source"] == 2700
                assert sum(r["draw_counts_by_domain"].values()) == 5400
            t = pd.read_csv(p.with_name(f"{arm}_training.csv"))
            assert len(t) == 900 and t.free_energy.iloc[0] == 0
            assert (t.free_energy.gt(0).any()) == (arm != "pair_only")
            identity.add(r["sampled_draws_sha"])
            if arm != "pair_only":
                capacity.add(r["trainable"])
        assert len(identity) == len(capacity) == 1


def frames(root, seeds):
    r = read(root / "scores.json")
    assert r["new_native_calls_during_score"] == 0 and r["code"] == digest(HERE / "score_local.py")
    df = pd.read_csv(root / "physical_leads.csv.gz", low_memory=False)
    assert len(df) == r["rows"] == len(seeds) * 74400
    assert set(df.seed) == set(seeds)
    weights(root, seeds, r)
    key = IDS + ["seed", "lead"]
    assert not df.duplicated(key + ["arm"]).any()
    traces = df.groupby(IDS + ["seed", "arm"]).lead
    assert traces.size().eq(20).all() and traces.min().eq(1).all() and traces.max().eq(20).all()
    assert df.ordinary_fraction.between(0, 1).all()
    assert df.pair_free_dot.abs().max() < 2e-8
    base = df[df.arm.eq("fixed_history")].set_index(key).mse.rename("reference")
    exact = df.assign(rebuild=df.mse - df.lead_energy + 2 * df.lead_dot).join(base, on=key)
    assert (exact.rebuild - exact.reference).abs().max() < 1e-7
    assert df[df.arm.eq("global_lead")].gate_spatial_variance.abs().max() < 1e-20
    assert df[df.arm.eq("pair_only")].free_energy.abs().max() == 0
    images = list(root.glob("*.png"))
    assert len(images) == 6
    for p in images:
        with Image.open(p) as image:
            assert image.width * 2 == image.height * 5


def verify_interventions():
    raw = pd.read_csv(HERE / "component_swap/physical_leads.csv.gz", low_memory=False)
    h = read(HERE / "component_swap/receipt.json")
    assert h["new_native_calls"] == 0 and h["code"] == digest(HERE / "component_swap.py")
    assert len(raw) == h["rows"] == 59520
    columns = IDS + ["lead", "architecture"]
    assert not raw.duplicated(columns + ["arm"]).any()
    z = raw.pivot(index=columns, columns="arm", values="mse")
    diff = z.balanced_pair_balanced_free + z.original_pair_original_free
    assert (diff - z.balanced_pair_original_free - z.original_pair_balanced_free).abs().max() < 2e-7

    x = HERE / "error_input"
    r = read(x / "receipt.json")
    data = pd.read_csv(x / "physical_leads.csv.gz", low_memory=False)
    assert len(data) == r["rows"] == 74400 and r["calls"] == 0
    assert r["code"] == digest(HERE / "error_input.py")
    assert not data.duplicated(IDS + ["lead", "arm", "error_input"]).any()
    for variant in ("motion", "shifted"):
        for arm in ("global_lead", "local_dynamic"):
            path = x / variant / "42" / f"{arm}.pt"
            ctrl = read(path.with_suffix(".json"))
            aligned = read(HERE / f"balanced/42/{arm}.json")
            assert ctrl["sampled_draws_sha"] == aligned["sampled_draws_sha"]
            assert ctrl["trainable"] == aligned["trainable"] and ctrl["updates"] == aligned["updates"]
            assert r["weights"][f"{variant}_{arm}"] == ctrl["weight"] == digest(path)


def audit(folder):
    root = (HERE if folder.name == "screen" else folder) / "issue_audit.csv"
    r = read(root.with_suffix(".json"))
    table = pd.read_csv(root)
    assert table.denoises.eq(4).all() and table.windows.sum() == 12
    assert table.relative_mse_drift.max() < .004
    assert r["one_native_trajectory"] and r["causal_change_preserves_first_10"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    p.add_argument("--seeds", type=int, nargs="+", default=(42,))
    a = p.parse_args()
    frames(a.output, a.seeds)
    audit(a.output)
    if a.output.name == 'balanced':
        verify_interventions()
    print("Verified matched training, all physical leads, spatial energy separation and live one-issue paths.")
