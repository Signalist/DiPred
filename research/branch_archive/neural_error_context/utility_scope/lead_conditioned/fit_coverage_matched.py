"""Run the file-count-matched neural coverage contrast."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coefficient_coverage import DOMAIN
from fit_leads import data, run_one
from fit_probe import retained, targets
from kinematics_data import device, digest
from lead_data import HERE
from readout_data import FIT, VALID, frozen_state


def subset(data_pack, selection):
    pack, frame, note = data_pack
    return {k: x[selection] for k, x in pack.items()}, frame.iloc[selection].reset_index(drop=True), note


def run(root, seeds, arms):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = frozen_state()
    train_data, val_data = data(FIT, frozen), data(VALID, frozen)
    reference = HERE / "coefficient_coverage_identity.json"
    pools = json.loads(reference.read_text())["pool_files"]
    removed = set(pools["all_source"]) - set(pools["include_high_equal_count"])
    train_meta = train_data[1]
    eligible = ~(train_meta.domain.eq(DOMAIN) & train_meta.file.isin(removed))
    ix = np.flatnonzero(eligible)
    vx = retained(val_data[1], "cylinder_high")
    a, b = subset(train_data, ix), subset(val_data, vx)
    assert len(a[1]) == len(retained(train_meta, "cylinder_high")) == 2087 and len(b[1]) == 356
    assert targets(a[1], "cylinder_high").sum() == 112
    assert not targets(b[1], "cylinder_high").any()
    keys = ["domain", "file"]
    external = val_data[1].loc[targets(val_data[1], "cylinder_high")]
    assert set(a[1][keys].itertuples(index=False, name=None)).isdisjoint(
        external[keys].itertuples(index=False, name=None)
    )
    note = dict(
        selector=digest(Path(__file__)), count_design=digest(reference),
        train_counts=len(a[1]), selection_counts=len(b[1]), removed_files=sorted(removed),
        high_training_windows=int(targets(a[1], "cylinder_high").sum()),
        excluded_selection_files=sorted(external.file.unique()),
        higher_conditions_in_training=True, new_native_calls=0,
    )
    for seed in seeds:
        out = root / f"cylinder_high_{seed}"
        out.mkdir(exist_ok=True, parents=True)
        (out / "coverage.json").write_text(json.dumps(note, indent=2) + "\n")
        run_one(out, "all", seed, 1200, a, b, arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "coverage_neural")
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--arms", nargs="+", choices=("prefix", "recurrent4"), default=("prefix", "recurrent4"))
    args = p.parse_args()
    run(args.output, args.seeds, args.arms)
