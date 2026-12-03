"""Change the supervision of one release on a shared legal history."""
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, groups
from .frozen_moving_patch_external import Archive
from .local_pulse_credit import Trajectory
from .native_feedback_loss import TAG as TRAIN_TAG
from .patch_rate_exchange import ANCHORS, FOLLOW, HORIZON, SEEDS, estimate, record
from .score_native_feedback_loss import load_arms
from .unbounded_patch_intervention import SharedDraw
from .train_signed_field import R

TAG = "native_feedback_intervention"
FAMILIES = {"rate": "rate_spatial", "wide": "wide_simple"}


def alternatives(native, nets, family, history, raw, t, parent):
    shared = SharedDraw(native, history, raw)
    branches = {"plain": parent}
    for name in ("native", "released"):
        issued, a, b = nets[f"{family}_{name}"].issue(shared, None, history, t)
        assert issued is raw
        branches[name] = (raw + a + b).contiguous()
    return branches


@torch.inference_mode()
def collect(native, nets, dataset, cases, role, seed):
    rows = []
    with Trajectory(native) as trace:
        for batch in groups(cases, 1 if role == "external_archive" else 4):
            truth = dataset.load(batch, HORIZON)
            prefix = truth[:, :, :20].contiguous()
            for family, stock in FAMILIES.items():
                model = nets[stock]
                history = prefix
                for t in range(0, max(ANCHORS)+20, 20):
                    published, raw = trace.issue(model, None, history, t)
                    if t in ANCHORS:
                        branches = alternatives(native, nets, family, history, raw, t, published)
                        for arm, branch in branches.items():
                            draw = raw
                            for step in range(FOLLOW+1):
                                start = t + step*20
                                if step:
                                    branch, draw = trace.issue(model, None, branch, start)
                                actual = truth[:, :, start+20:start+40]
                                record(rows, batch, branch, draw, actual,
                                       role=role, seed=seed, family=family, arm=arm, t=t, step=step)
                    history = published
        expected = len(cases)*len(FAMILIES)*4*(max(ANCHORS)//20+1+len(ANCHORS)*3*FOLLOW)
        assert trace.calls == expected
    data = pd.DataFrame(rows)
    assert data[data.step==0].groupby(["family","file","origin","t"]).raw_mse.nunique().eq(1).all()
    return data, trace.calls


def summarize(data):
    metrics = ["mse", "raw_mse", "mean_field", "within", "lag4"]
    results = []
    for (role, family), records in data.groupby(["role", "family"]):
        for anchor, cohort in (*records.groupby("t"), ("both", records)):
            for interval, selection in (("release", "step==0"), ("next", "step==1"), ("follow", "step>0")):
                subset = cohort.query(selection)
                per_file = subset.groupby(["condition", "file", "arm"])[metrics].mean().unstack()
                for metric in metrics:
                    for control in ("plain", "released"):
                        values = per_file[metric]
                        table = pd.DataFrame({"native": values[control] - values.native,
                                              "zero": 0., "field_energy": values[control]})
                        results.append(dict(role=role, family=family, anchor=anchor, interval=interval,
                                            metric=metric, control=control, **estimate(table, "native", role)))
    return pd.DataFrame(results)


def main():
    native = Native()
    dev = Episodes("dipred", "dev")
    archive = Archive()
    dev_cases = dev.cases(400, "dev")
    results, ledger = [], []
    for seed in SEEDS:
        nets, weights = load_arms(seed)
        for role, dataset, cases in (("development", dev, dev_cases), ("external_archive", archive, archive.rows)):
            rows, calls = collect(native, nets, dataset, cases, role, seed)
            results.append(rows)
            ledger.append(dict(role=role, seed=seed, calls=calls,
                               weights={a: v["weight"] for a, v in weights.items()},
                               cases=[(r["file"], r["start"]) for r in cases]))
            print(seed, role, len(cases), calls, flush=True)
    windows = pd.concat(results, ignore_index=True)
    output = R / f"{TAG}_windows.csv.gz"
    windows.to_csv(output, index=False)
    grouped = summarize(windows)
    grouped.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_audit.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
             parent_experiment=TRAIN_TAG, output=sha(output), anchors=ANCHORS, follow=FOLLOW, runs=ledger),
        indent=2) + "\n")
    print(grouped.query('anchor=="both" and interval=="next" and metric=="raw_mse"').round(5).to_string(index=False))


if __name__ == "__main__":
    main()
