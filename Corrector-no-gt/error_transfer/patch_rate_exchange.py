"""Cross the mean and centered residuals of two frozen coefficient models."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, groups
from .frozen_moving_patch_external import Archive
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .patch_rate_state import load_rate
from .train_signed_field import R
from .unbounded_patch_intervention import SharedDraw
from .unbounded_patch_point import load_spatial

TAG = "patch_rate_exchange"
SEEDS = (42, 7)
HORIZON = 200
ANCHORS = (20, 140)
FOLLOW = 2
ORIGINAL = "spatial"
RATE = "rate"
MEAN_RATE = "rate_mean"
WAVE_RATE = "rate_variation"
ARMS = (ORIGINAL, RATE, MEAN_RATE, WAVE_RATE)
METRICS = ("mse", "mean_field", "within", "lag4", "raw_mse")


def mix(original, rate):
    mean_change = (rate - original).mean(2, keepdim=True)
    return {
        ORIGINAL: original,
        RATE: rate,
        MEAN_RATE: original + mean_change,
        WAVE_RATE: rate - mean_change,
    }


def shared_predictions(native, models, history, raw, t):
    shared = SharedDraw(native, history, raw)
    outputs = {}
    for name, net in models.items():
        prediction, correction, extra = net.issue(shared, None, history, t)
        assert prediction is raw
        outputs[name] = (raw + correction + extra).contiguous()
    return mix(outputs[ORIGINAL], outputs[RATE])


class MixedCorrector:
    def __init__(self, name, models):
        self.name = name
        self.models = models

    def issue(self, native, context, history, t):
        raw, a, b = self.models[ORIGINAL].issue(native, context, history, t)
        drawn = SharedDraw(native, history, raw)
        shared, c, d = self.models[RATE].issue(drawn, context, history, t)
        assert shared is raw
        residual = mix(a + b, c + d)[self.name]
        return raw, residual, torch.zeros_like(raw)


def moments(prediction, raw, truth):
    error = prediction - truth
    mean = error.mean(2, keepdim=True)
    delta = error[:, :, 4:] - error[:, :, :-4]
    return torch.stack([v.square().mean((1, 2, 3, 4)) for v in (error, mean, error-mean, delta, raw-truth)], 1)


def record(rows, batch, prediction, raw, truth, **keys):
    values = moments(prediction, raw, truth).tolist()
    for case, observation in zip(batch, values):
        rows.append(dict(condition=case["re"], file=case["file"], origin=case["start"],
                         **keys, **dict(zip(METRICS, observation))))


@torch.inference_mode()
def collect(native, dataset, cases, models, role, seed):
    result = []
    autonomous = {**models, **{name: MixedCorrector(name, models) for name in (MEAN_RATE, WAVE_RATE)}}
    batch_size = 1 if role == "external_archive" else 4
    with Trajectory(native) as trace:
        for batch in groups(cases, batch_size):
            truth = dataset.load(batch, HORIZON)
            prefix = truth[:, :, :20].contiguous()
            for arm, net in autonomous.items():
                history = prefix
                for t in range(0, HORIZON, 20):
                    released, raw = trace.issue(net, None, history, t)
                    record(result, batch, released, raw, truth[:, :, t+20:t+40],
                           role=role, seed=seed, parent="own", arm=arm, t=t, step=0)
                    if arm in models and t in ANCHORS:
                        branches = shared_predictions(native, models, history, raw, t)
                        torch.testing.assert_close(branches[arm], released, atol=1.e-7, rtol=0.)
                        for edited_arm, field in branches.items():
                            own_raw = raw
                            for step in range(FOLLOW+1):
                                after = t + 20*step
                                if step:
                                    field, own_raw = trace.issue(models[ORIGINAL], None, field.contiguous(), after)
                                record(result, batch, field, own_raw, truth[:, :, after+20:after+40],
                                       role=role, seed=seed, parent=arm, arm=edited_arm, t=t, step=step)
                    history = released
        expected = 4*len(cases)*(len(ARMS)*(HORIZON//20) + len(models)*len(ANCHORS)*len(ARMS)*FOLLOW)
        assert trace.calls == expected
    return pd.DataFrame(result), trace.calls


def contrasts(values):
    return pd.DataFrame({
        "mean": values[ORIGINAL] - values[MEAN_RATE],
        "variation": values[ORIGINAL] - values[WAVE_RATE],
        "full": values[ORIGINAL] - values[RATE],
        "interaction": values[MEAN_RATE] + values[WAVE_RATE] - values[ORIGINAL] - values[RATE],
        "zero": 0.,
        "field_energy": values[ORIGINAL],
    })


def estimate(table, name, role):
    if role != "external_archive":
        return gain_difference(table, name, "zero")
    assert table.index.get_level_values("condition").is_unique
    values = table[[name, "field_energy"]].to_numpy()
    draw = np.random.default_rng(679).integers(len(values), size=(10000, len(values)))
    ratio = lambda x: 100*x[..., 0]/x[..., 1]
    lo, hi = np.quantile(ratio(values[draw].mean(1)), [.025, .975])
    return dict(delta_pct=ratio(values.mean(0)), p025=lo, p975=hi,
                files=len(values), better=int((values[:, 0] > 0).sum()))


def summarize(data):
    result = []
    for (role, parent), rows in data.groupby(["role", "parent"]):
        slices = [("main", -1, rows[rows.t >= 20])] if parent == "own" else [
            (name, t, portion.query(query))
            for t, portion in rows.groupby("t")
            for name, query in (("release", "step==0"), ("follow", "step>0"))
        ]
        for interval, t, subset in slices:
            fields = subset.groupby(["condition", "file", "arm"])[list(METRICS)].mean().unstack()
            for metric in METRICS:
                table = contrasts(fields[metric])
                for effect in ("mean", "variation", "full", "interaction"):
                    result.append(dict(role=role, parent=parent, interval=interval, t=t, metric=metric,
                                       effect=effect, **estimate(table, effect, role)))
    return pd.DataFrame(result)


def main():
    native = Native()
    dev = Episodes("dipred", "dev")
    ext = Archive()
    data, ledger = [], []
    for seed in SEEDS:
        original, m0 = load_spatial(seed)
        rate, m1 = load_rate("rate_spatial", seed)
        models = {ORIGINAL: original, RATE: rate}
        for role, dataset, cases in (("development", dev, dev.cases(400, "dev")),
                                     ("external_archive", ext, ext.rows)):
            rows, calls = collect(native, dataset, cases, models, role, seed)
            data.append(rows)
            ledger.append(dict(seed=seed, role=role, calls=calls,
                               weights={ORIGINAL: m0["weight"], RATE: m1["weight"]},
                               cases=[(case["file"], case["start"]) for case in cases]))
            print(seed, role, len(cases), calls, flush=True)
    windows = pd.concat(data, ignore_index=True)
    rows = R / f"{TAG}_windows.csv.gz"
    windows.to_csv(rows, index=False)
    summary = summarize(windows)
    summary.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_audit.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
             rows=sha(rows), horizon=HORIZON, anchors=ANCHORS, follow=FOLLOW, runs=ledger), indent=2) + "\n")
    print(summary.query('parent=="own" and metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    main()
