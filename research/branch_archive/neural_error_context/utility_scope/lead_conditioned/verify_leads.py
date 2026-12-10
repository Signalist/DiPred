"""Verify matched model, data, budget, causal and physical-score receipts."""

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from kinematics_data import digest
from lead_data import ARMS, HERE, identity
from readout_data import FIT, VALID
from score_directions import IDS, PRIOR


def read(path):
    return json.loads(path.read_text())


def cohort(folder, scope, arms, steps):
    receipt = read(folder / "scores.json")
    assert receipt["arms"] == list(arms) and set(receipt["weights"]) == set(arms)
    assert receipt["code"] == digest(HERE / "score_leads.py")
    assert receipt["native_calls"] == 0 and receipt["prior"] == digest(PRIOR)
    assert receipt["validation"] == {r: identity(r) for r in VALID}
    samplers = set()
    params = set()
    for arm in arms:
        weight = folder / f"{arm}.pt"
        note = read(weight.with_suffix(".json"))
        assert note["fit"] == {r: identity(r) for r in FIT}
        assert note["validation"] == receipt["validation"]
        assert note["fitter"] == digest(HERE / "fit_leads.py")
        assert note["model"] == digest(HERE / "lead_model.py")
        assert digest(weight) == note["weights"] == receipt["weights"][arm]
        assert note["steps"] == steps and note["scope"] == scope and note["seed"] == 42
        expect = (2199, 372) if scope == "all" else (2087, 356)
        assert (note["fit_windows"], note["val_windows"]) == expect
        params.add(torch.load(weight, map_location="cpu")["params"])
        samplers.add(note["sampler"])
        log = pd.read_csv(folder / f"{arm}_training.csv")
        assert len(log) == steps + 1 and log.coefficient.iloc[0] == 0
        assert log.transition_gradient.iloc[1:6].max() > 0 and log.state_variance.iloc[:6].min() > 0
        if steps == 1200:
            short = pd.read_csv(HERE / "screen" / folder.name / f"{arm}_training.csv")
            cols = ["risk", "energy", "coefficient", "transition_gradient"]
            a, b = short[cols].iloc[:600], log[cols].iloc[:600]
            drift = (a - b).abs().mean() / a.abs().mean().clip(lower=1e-9)
            assert drift.max() < .006, drift
    assert len(samplers) == len(params) == 1

    raw = pd.read_csv(folder / "physical_leads.csv.gz", low_memory=False)
    assert len(raw) == (len(arms) + 1) * 372 * 20 == receipt["rows"]
    keys = IDS + ["seed", "arm"]
    assert raw.lead.between(1, 20).all() and not raw.duplicated(keys + ["lead"]).any()
    assert raw.groupby(keys).lead.size().eq(20).all()
    np.testing.assert_allclose(raw.groupby(keys).mse.mean(),
                               raw.groupby(keys)[["dynamic", "mean_field"]].mean().sum(axis=1),
                               atol=3e-9, rtol=1e-5)
    core = raw[raw.arm.eq("frozen_center")][IDS + ["seed", "lead", "mse"]]
    match = raw.merge(core, on=IDS + ["seed", "lead"], validate="many_to_one", suffixes=("", "_center"))
    np.testing.assert_allclose(match.mse_center - match.mse, 2 * match.lead_alignment - match.lead_energy,
                               atol=2e-8, rtol=1e-4)
    diag = pd.read_csv(folder / "state_reset_leads.csv.gz")
    assert len(diag) == 14880 and set(diag.arm) == {"recurrent1", "recurrent4"}
    paired = diag.merge(raw[IDS+["lead", "arm", "mse"]], on=IDS+["lead", "arm"], validate="one_to_one")
    assert len(paired) == len(diag)
    np.testing.assert_allclose(paired.carry, paired.mse, rtol=.001, atol=2e-9)
    assert abs(paired.carry.mean() / paired.mse.mean() - 1) < 2e-5
    torch.testing.assert_close(torch.as_tensor(diag.loc[diag.lead.eq(1), "carry"].to_numpy()),
                               torch.as_tensor(diag.loc[diag.lead.eq(1), "reset"].to_numpy()), rtol=0, atol=0)
    diag_id = read(folder / "state_reset.json")
    assert diag_id["native_calls"] == 0 and diag_id["code"] == digest(HERE / "state_diagnostic.py")
    assert all(receipt["weights"][k] == v for k, v in diag_id["weights"].items())
    figs = list(folder.glob("*.png"))
    assert len(figs) == (6 if scope == "all" else 4)
    for png in figs:
        with Image.open(png) as plot:
            assert plot.width * 2 == plot.height * 5
    return len(raw), params.pop()


def coverage():
    registration = HERE / "coefficient_coverage_identity.json"
    design = read(registration)
    assert design["code"] == digest(HERE / "coefficient_coverage.py")
    assert design["query_windows"] == 64 and design["diagnostic_only"] and design["native_calls"] == 0
    assert {k: len(v) for k, v in design["pool_files"].items()} == {
        "all_source": 48, "exclude_high": 34, "include_high_equal_count": 34,
    }
    positives = set(design["pool_files"]["all_source"]) - set(design["pool_files"]["exclude_high"])
    assert len(positives) == 14 and positives <= set(design["pool_files"]["include_high_equal_count"])
    content = pd.read_csv(HERE / "coefficient_content_audit.csv")
    assert len(content) == 8 and content.exact_source_frames.eq(0).all()
    neighbours = pd.read_csv(HERE / "coefficient_neighbours.csv.gz")
    assert len(neighbours) == 16 * 32 * 8 * 6
    assert set(neighbours.train_file).isdisjoint(set(neighbours.query_file))
    raw = pd.read_csv(HERE / "coefficient_coverage_leads.csv.gz")
    assert len(raw) == 10240 and raw.lead.between(1, 20).all()
    snapshot = gzip.decompress((HERE / "fit_coverage_initial.py.gz").read_bytes())
    old = hashlib.sha256(snapshot).hexdigest()
    current = digest(HERE / "fit_coverage_matched.py")
    for seed in (42, 7, 109):
        directory = HERE / "coverage_neural" / f"cylinder_high_{seed}"
        note = read(directory / "coverage.json")
        assert note["selector"] in ({old, current} if seed == 42 else {current})
        assert note["count_design"] == digest(registration) and note["new_native_calls"] == 0
        assert note["train_counts"] == 2087 and note["selection_counts"] == 356
        assert set(note["excluded_selection_files"]) == set(neighbours.query_file)
        assert set(note["excluded_selection_files"]).isdisjoint(set(design["pool_files"]["all_source"]))
        assert len(note["removed_files"]) == 14 and note["high_training_windows"] == 112
        arms = ("prefix", "recurrent4") if seed == 42 else ("prefix",)
        verify_coverage_scores(directory, seed, arms)
        if seed != 42:
            verify_coverage_scores(HERE / "coverage_excluded" / directory.name, seed, ("prefix",))
    pairs = pd.read_csv(HERE / "neural_coverage_pairs.csv")
    assert set(pairs.seed) == {"42", "7", "109", "mean_risk"} and pairs.trajectories.eq(2).all()
    pictures = list((HERE / "coverage_figures").glob("*.png"))
    assert len(pictures) == 4
    for path in pictures:
        with Image.open(path) as plot:
            assert plot.width * 2 == plot.height * 5
    curves = pd.read_csv(HERE / "coverage_figures" / "physical_curves.csv")
    assert curves.groupby(["rate", "arm"]).lead.nunique().eq(20).all()
    print("Verified disjoint 48-to-8 cylinder files, 10,240 retrieval rows, and six matched neural coverage fits.")


def verify_coverage_scores(folder, seed, arms):
    receipt = read(folder / "scores.json")
    assert receipt["code"] == digest(HERE / "score_leads.py") and receipt["native_calls"] == 0
    assert receipt["rows"] == 372 * 20 * (1 + len(arms)) and receipt["arms"] == list(arms)
    readers = set()
    for arm in arms:
        path = folder / f"{arm}.pt"
        fit = read(path.with_suffix(".json"))
        assert fit["seed"] == seed and fit["steps"] == 1200
        assert fit["fit_windows"] == 2087 and fit["val_windows"] == 356
        assert fit["fitter"] == digest(HERE / "fit_leads.py") and fit["model"] == digest(HERE / "lead_model.py")
        assert fit["weights"] == receipt["weights"][arm] == digest(path)
        readers.add(fit["sampler"])
    assert len(readers) == 1
    records = pd.read_csv(folder / "physical_leads.csv.gz", low_memory=False)
    assert len(records) == receipt["rows"] and records.seed.eq(seed).all()
    assert not records.duplicated(IDS + ["arm", "lead"]).any()
    assert records.groupby(IDS + ["arm"]).lead.nunique().eq(20).all()


def run():
    rows = 0
    sizes = set()
    for root, steps, arms in (("screen", 600, ARMS), ("budget1200", 1200, ARMS[:3])):
        for scope in ("all", "cylinder_high"):
            n, size = cohort(HERE / root / f"{scope}_42", scope, arms, steps)
            rows += n
            sizes.add(size)
    assert len(sizes) == 1
    live = pd.read_csv(HERE / "issue_audit.csv")
    assert live.denoises.eq(4).all() and live.windows.eq(8).all() and live.max_diff.lt(.001).all()
    assert live.mse_drift.lt(.004).all() and live.past_tokens_unchanged.all()
    print(f"Verified 16 matched heads with {sizes.pop()} parameters, {rows:,} physical lead scores, "
          "59,520 state-reset rows, 20 figures and three standalone issue checks.")
    coverage()


if __name__ == "__main__":
    run()
