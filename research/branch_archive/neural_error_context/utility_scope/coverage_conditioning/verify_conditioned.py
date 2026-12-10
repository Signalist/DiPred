"""Verify matched counts, out-of-file profiles, physical scores and inference."""

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from coverage_splits import CYLINDER, HERE
from kinematics_data import digest
from score_directions import IDS, PRIOR


def read(path):
    return json.loads(path.read_text())


def check(root, work, seeds, names):
    base = HERE / root
    scores = read(base / "scores.json")
    archived = gzip.decompress((HERE / "score_initial.py.gz").read_bytes())
    assert scores["scorer"] in {hashlib.sha256(archived).hexdigest(), digest(HERE / "score_conditioned.py")}
    assert scores["native_calls"] == 0 and scores["prior"] == digest(PRIOR)
    assert scores["rows"] == work
    sampler = {}
    for directory in base.glob("gap*"):
        selection = directory / "selection.json"
        note = read(selection)
        assert note["training_windows"] == 2087 and note["selection_windows"] == 356
        assert note["query_outside_fit_and_selection"] and len(note["query_files"]) == 2
        assert len(note["excluded_training_files"]) == len(note["local_training_files"]) == 14
        assert note["profile_code"] == digest(HERE / "observation_profile.py")
        assert note["split_code"] == digest(HERE / "coverage_splits.py")
        path = directory / "observed_banks.pt"
        assert digest(path) == note["banks"]
        bank = torch.load(path, map_location="cpu")
        assert len(bank["banks"]) == 4 and all(b["centres"].shape == (32, 24, 19) for b in bank["banks"])
        assert all(t.isfinite().all() for b in bank["banks"] for t in b.values())
        mask = names[note["design"]]
        for label in mask:
            for seed in seeds:
                saved = directory / f"{label}_{seed}"
                manifest = read(saved / "profile.json")
                weight = saved / "prefix.pt"
                key = (note["fold"], note["design"], seed)
                head = read(saved / "prefix.json")
                log = pd.read_csv(saved / "prefix_training.csv")
                assert manifest["selection"] == digest(selection)
                assert manifest["weights"] == head["weights"] == digest(weight)
                assert scores["weights"][f"{directory.name}_{label}_{seed}"] == digest(weight)
                assert head["fit_windows"] == 2087 and head["val_windows"] == 356 and head["steps"] == 900
                assert head["fitter"] == digest(HERE.parent / "lead_conditioned" / "fit_leads.py")
                assert head["model"] == digest(HERE.parent / "lead_conditioned" / "lead_model.py")
                script = "fit_contiguous.py" if root == "contiguous" else "fit_conditioned.py"
                assert manifest["fitter"] == digest(HERE / script)
                assert len(log) == 901 and log.coefficient.iloc[0] == 0
                assert log.transition_gradient.iloc[1:6].max() > 0
                assert torch.load(weight, map_location="cpu")["params"] == 21650
                sampler.setdefault(key, set()).add(head["sampler"])
    assert all(len(v) == 1 for v in sampler.values())
    raw = pd.read_csv(base / "physical_leads.csv.gz", low_memory=False)
    assert len(raw) == work and (raw.lead.between(1, 20)).all()
    by = IDS + ["fold", "seed", "arm"]
    assert not raw.duplicated(by + ["lead"]).any()
    assert raw.groupby(by).lead.nunique().eq(20).all()
    whole = raw.groupby(by)[["mse", "dynamic", "mean_field"]].mean()
    np.testing.assert_allclose(whole.mse, whole.dynamic + whole.mean_field, rtol=1e-5, atol=3e-9)
    cylinder = raw[raw.domain.eq(CYLINDER)]
    assert cylinder.file.nunique() == 8 and cylinder.groupby("file").fold.nunique().eq(1).all()
    assert set(raw.seed) == set(seeds)
    if root == "contiguous":
        assert scores["previous"] == digest(HERE / "screen" / "physical_leads.csv.gz")


def run():
    check("screen", 30400, (42,), dict(near=("zero",), blocked=("zero", "coverage", "activity")))
    check("contiguous", 6080, (42,), dict(blocked=("coverage",)))
    check("repeat", 36480, (7, 109), dict(near=("zero",), blocked=("zero",)))
    live = pd.read_csv(HERE / "issue_audit.csv")
    assert live.denoises.eq(4).all() and live.windows.eq(8).all()
    assert live.max_difference.lt(.001).all() and live.mse_drift.lt(.004).all()
    assert live.feature_depends_only_on_observed_channels.all()
    data = pd.read_csv(HERE / "profile_range.csv")
    assert len(data) == 32 and set(data.bank_assignment) == {"contiguous", "hashed"}
    distribution = pd.read_csv(HERE / "matched_seed_files.csv")
    assert distribution.groupby(["file", "rate", "arm"]).seed.nunique().eq(3).all()
    assert distribution.file.nunique() == 8
    risk = pd.read_csv(HERE / "risk_probe_files.csv")
    assert len(risk) == 192 and risk.groupby(["rate", "target", "features"]).file.nunique().eq(8).all()
    curves = pd.read_csv(HERE / "summary_figures" / "coverage_curves.csv")
    assert curves.groupby(["rate", "arm"]).lead.nunique().eq(20).all()
    plots = list(HERE.rglob("*.png"))
    assert len(plots) == 16
    for path in plots:
        with Image.open(path) as p:
            assert p.width * 2 == p.height * 5
    print("Verified 36 matched heads, 72,960 physical lead rows, eight disjoint query files, "
          "16 figures and the single-trajectory issue.")


if __name__ == "__main__":
    run()
