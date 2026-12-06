"""Pair initial-only and persistent-state forecasts on identical physical windows."""

import json
from pathlib import Path

import pandas as pd

from analyze_alignment import paired
from fit_innovation import HERE
from innovation_model import MODES
from kinematics_data import digest
from score_calibrator import METRICS
from score_directions import IDS


ROOTS = {"initial_only": HERE / "screen", "persistent": HERE / "persistent"}
FILE = ["schedule", "anchor", "role", "domain", "file", "rate", "arm"]


def read(path):
    return json.loads(path.read_text())


def reports():
    heads = {name: pd.read_csv(root / "physical_leads.csv.gz", low_memory=False)
             .assign(schedule=name) for name, root in ROOTS.items()}
    rows = pd.concat(heads.values(), ignore_index=True)
    key = IDS + ["anchor", "arm", "lead", "schedule"]
    assert not rows.duplicated(key).any()
    seeds = rows.seed.unique()
    assert list(seeds) == [42]
    aligned = rows[rows.arm.eq("fixed")].pivot(index=IDS + ["anchor", "lead"], columns="schedule", values="mse")
    assert (aligned.initial_only - aligned.persistent).abs().max() < 1e-10
    goals = list(METRICS[:5])
    cells = rows.groupby(FILE)[goals].mean()
    for label, subset in (("first", rows.lead.eq(1)), ("early5", rows.lead.le(5)), ("late5", rows.lead.ge(16))):
        cells[label] = rows[subset].groupby(FILE).mse.mean()
    result = []
    table = cells.reset_index()
    for (anchor, arm), block in table[table.arm.isin((*MODES, "signed_reset"))].groupby(["anchor", "arm"]):
        for name, group in [("all_domains", block), *block.groupby("domain")]:
            for metric in METRICS:
                if q := paired(group, metric, "schedule", "persistent", "initial_only"):
                    result.append(dict(anchor=anchor, arm=arm, cohort=name, metric=metric, **q))
    root = HERE / "retention_comparison"
    root.mkdir(exist_ok=True)
    pd.DataFrame(result).to_csv(root / "paired.csv", index=False)
    key = ["schedule", "anchor", "role", "domain", "file", "rate", "lead"]
    reset = rows[rows.arm.eq("signed")].groupby(key)[["state_delta_mse", "state_delta_dot"]].mean()
    reset.reset_index().to_csv(root / "state_by_file_and_lead.csv.gz", index=False)
    focus = reset.groupby(level=["schedule", "anchor", "domain", "lead"]).mean().reset_index()
    focus["state_net_gain"] = 2 * focus.state_delta_dot - focus.state_delta_mse
    focus.to_csv(root / "state_curves.csv", index=False)
    for m in MODES:
        a, b = (read(p / "42" / f"{m}.json") for p in ROOTS.values())
        for prop in ("draw_hash", "trainable", "updates", "velocity_scale", "auxiliary_weight"):
            assert a[prop] == b[prop]
        assert b["persistent_observation"]
    (root / "receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), score_cards={k: digest(p / "scores.json") for k, p in ROOTS.items()},
        sources={k: digest(p / "physical_leads.csv.gz") for k, p in ROOTS.items()}, checks=len(rows),
        same_training_draws_and_capacity=True, new_native_calls=0,
    ), indent=2) + "\n")
    print("Verified paired initial-only and persistent predictions and wrote state-effect curves.", flush=True)


if __name__ == "__main__":
    reports()
