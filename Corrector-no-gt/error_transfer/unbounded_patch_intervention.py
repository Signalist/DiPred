"""Replace one correction on a common history, then reuse a common rollout model."""
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .score_unbounded_patch_point import SEEDS
from .train_gated_patch import load as load_gated
from .train_signed_field import R, partitions
from .unbounded_patch_point import arm_with_pointwise_state, load_point, load_spatial

TAG = "unbounded_patch_intervention"
PARENTS = ("spatial", "wide_simple")
ANCHORS = (20, 180, 380, 580)
FOLLOW = 3
HORIZON = 800
ARMS = ("spatial", "wide_simple", "point", "same_point", "mean_update", "variation_update")
COMPARISONS = (("spatial", "wide_simple"), ("spatial", "point"), ("spatial", "same_point"),
               ("mean_update", "point"), ("variation_update", "point"))


class SharedDraw:
    def __init__(self, native, history, raw):
        self.mean = native.mean
        self.std = native.std
        self.history = history
        self.raw = raw

    def __call__(self, history):
        assert history.data_ptr() == self.history.data_ptr()
        return self.raw


def releases(native, models, history, raw, t, parent, released):
    shared = SharedDraw(native, history, raw)
    result = {}
    for name, net in models.items():
        issued, residual, extra = net.issue(shared, None, history, t)
        assert issued is raw
        result[name] = (raw + residual + extra).contiguous()
    torch.testing.assert_close(result[parent], released, atol=1e-7, rtol=0.)
    change = result["spatial"] - result["point"]
    mean = change.mean(dim=2, keepdim=True)
    result["mean_update"] = (result["point"] + mean).contiguous()
    result["variation_update"] = (result["spatial"] - mean).contiguous()
    return result


def moments(released, raw, truth):
    error = released - truth
    axes = (1, 2, 3, 4)
    return torch.stack((error.square().mean(axes), (raw - truth).square().mean(axes),
                        (error[:, :, 4:] - error[:, :, :-4]).square().mean(axes)), dim=1)


@torch.inference_mode()
def collect(native, models, cases, dataset, seed, role):
    results = []
    with Trajectory(native) as trace:
        for batch in groups(cases, 4):
            truth = dataset.load(batch, HORIZON)
            prefix = truth[:, :, :20].contiguous()
            for parent in PARENTS:
                history = prefix
                for t in range(0, max(ANCHORS) + 20, 20):
                    released, raw = trace.issue(models[parent], None, history, t)
                    if t in ANCHORS:
                        branches = releases(native, models, history, raw, t, parent, released)
                        for arm, branch in branches.items():
                            base = raw
                            for step in range(FOLLOW + 1):
                                start = t + 20 * step
                                if step:
                                    branch, base = trace.issue(models["spatial"], None, branch, start)
                                actual = truth[:, :, start + 20 : start + 40]
                                measures = moments(branch, base, actual).tolist()
                                for case, (mse, native_mse, lag4) in zip(batch, measures):
                                    results.append(dict(role=role, seed=seed, parent=parent, arm=arm,
                                                        condition=case["re"], file=case["file"], origin=case["start"],
                                                        t=t, step=step, mse=mse, native_mse=native_mse, lag4=lag4))
                    history = released
        expected = len(cases) * len(PARENTS) * (max(ANCHORS) // 20 + 1 + len(ANCHORS) * len(ARMS) * FOLLOW) * 4
        assert trace.calls == expected
    table = pd.DataFrame(results)
    shared_raw = table[table.step == 0].groupby(["parent", "file", "origin", "t"]).native_mse.nunique()
    assert shared_raw.eq(1).all()
    return table, trace.calls


def summarize(data):
    reports = []
    for (role, parent, t), rows in data.groupby(["role", "parent", "t"]):
        for interval, picked in (("release", rows[rows.step == 0]),
                                 ("next", rows[rows.step == 1]),
                                 ("follow", rows[rows.step > 0])):
            table = picked.groupby(["condition", "file", "arm"])[["mse", "native_mse", "lag4"]].mean().unstack()
            for metric in ("mse", "native_mse", "lag4"):
                for arm, control in COMPARISONS:
                    values = (-table[metric]).assign(field_energy=table[metric][control])
                    reports.append(dict(role=role, parent=parent, t=t, interval=interval, metric=metric,
                                        arm=arm, control=control, **gain_difference(values, arm, control)))
    return pd.DataFrame(reports)


def main():
    native = Native()
    dev = Episodes("dipred", "dev")
    _, held = partitions(Episodes("dipred", "fit"))
    data, runs = [], []
    for seed in SEEDS:
        spatial, a = load_spatial(seed)
        point, b = load_point(seed)
        wide, c = load_gated("wide_simple", seed)
        models = dict(spatial=spatial, point=point, wide_simple=wide,
                      same_point=arm_with_pointwise_state(spatial))
        for role, dataset in (("development", dev), ("source_selection", held)):
            cases = dataset.cases(HORIZON, "dev")
            results, calls = collect(native, models, cases, dataset, seed, role)
            data.append(results)
            runs.append(dict(seed=seed, role=role, calls=calls,
                             weights=dict(spatial=a["weight"], point=b["weight"], wide_simple=c["weight"]),
                             cases=[(r["file"], r["start"]) for r in cases]))
            print(seed, role, len(cases), calls, flush=True)
    data = pd.concat(data, ignore_index=True)
    keys = ["role", "parent", "arm", "condition", "file", "origin", "t", "step"]
    assert data.groupby(keys).size().eq(len(SEEDS)).all()
    output = R / f"{TAG}_windows.csv.gz"
    data.to_csv(output, index=False)
    summarize(data).to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(
        json.dumps(dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
                        anchors=ANCHORS, follow_windows=FOLLOW, runs=runs, output=sha(output)), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
