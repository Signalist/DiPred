"""Reproduce prefix scale measurements and aggregate the two source displacement screens."""
import h5py
import numpy as np
import pandas as pd
import torch

from flow import RAW, records
from .data import ROOT


def prefix_scales(source):
    rows = []
    for case in source:
        with h5py.File(RAW / case["file"], "r") as fields:
            starts = np.linspace(0, case["frames"] - 220, 4, dtype=int)
            for start in starts:
                prefix = np.stack([
                    fields[name][start:start + 20, ::2, ::2] for name in ("u", "v")
                ]).astype(np.float64)
                variance = np.square(prefix - prefix.mean(axis=1, keepdims=True)).mean()
                rms = max(variance**0.5, 0.005)
                rows.append(dict(file=case["file"], condition=case["re"], origin=start,
                                 rms=rms, relative_weight=(rms / 0.02)**2))
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "results/full_residual_prefix_scales.csv", index=False)
    power = frame.groupby("condition").relative_weight.mean()
    print("per-condition range of relative weights", power.min(), power.max(),
          "ratio", power.max() / power.min())


def displacement_summary(source):
    source_files = {case["file"] for case in source}
    result = []
    keys = ["mode", "policy"]
    metrics = ["mse", "selected_mse", "symmetric_mse", "reverse_mse", "active", "direction_hit"]
    for seed in (42, 7):
        weights = torch.load(ROOT / "weights" / f"full_shift_choice_s{seed}.pt", map_location="cpu")
        trained, held = set(weights["fit"]), set(weights["held"])
        assert not trained & held and trained | held == source_files
        train_re = {r["re"] for r in source if r["file"] in trained}
        held_re = {r["re"] for r in source if r["file"] in held}
        assert not train_re & held_re
        data = pd.read_csv(ROOT / "results" / f"full_shift_choice_source_s{seed}.csv.gz")
        assert set(data.file) == held and set(data.condition) == held_re
        assert set(data.t) == set(range(20, 200, 20))
        assert not data.duplicated(keys + ["file", "origin", "t"]).any()
        assert set(data["mode"]) == {"current", "history"}
        assert set(data.policy) == {"oracle", "always_move", "selected"}
        assert data.groupby(keys + ["file"]).size().eq(4 * 9).all()
        assert np.isfinite(data[metrics]).all().all()
        files = data.groupby(keys + ["condition", "file"])[metrics].mean()
        conditions = files.groupby(keys + ["condition"]).mean()
        overall = conditions.groupby(keys).mean().assign(condition="equal_Re").set_index(
            "condition", append=True)
        scored = pd.concat([conditions, overall]).reset_index()
        scored["seed"] = seed
        scored["gain_pct"] = 100 * (scored.mse - scored.selected_mse) / scored.mse
        scored["vs_symmetric_pct"] = 100 * (scored.symmetric_mse - scored.selected_mse) / scored.mse
        result.append(scored)
    pd.concat(result, ignore_index=True).to_csv(
        ROOT / "results/full_shift_choice_source_summary.csv", index=False)


if __name__ == "__main__":
    training = records("train")
    prefix_scales(training)
    displacement_summary(training)
