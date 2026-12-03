"""Train and test residual corrections for exactly 20 observed and 20 predicted frames."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import ROOT, Episodes, groups
from .full_residual_train import atomic_save
from .gated_patch_state import WideSimple
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .reflected_residual_training import Reference
from .signed_field_recurrence import UNIT, SignedField
from .train_signed_field import R, partitions
from .unbounded_patch_intervention import SharedDraw
from .unbounded_patch_point import ARM, UnboundedPointControl, arm_with_pointwise_state
from .unbounded_patch_state import UnboundedPatchState

TAG = "single_window_residual"
FRAMES = 20
BATCH = 4
STEPS = 480
CHECK_EVERY = 120
ARMS = ("simple", "wide_simple", "spatial", "point", "framewise")
PAIRS = (("simple", "no_corrector"), ("wide_simple", "no_corrector"),
         ("spatial", "no_corrector"), ("spatial", "simple"), ("spatial", "wide_simple"),
         ("spatial", "point"), ("spatial", "framewise"), ("point", "framewise"),
         ("spatial", "edited_point"), ("spatial", "edited_framewise"))


def build(arm):
    if arm == "simple":
        return SignedField("simple")
    if arm == "wide_simple":
        return WideSimple()
    if arm == "point":
        return UnboundedPointControl(ARM)
    if arm in ("spatial", "framewise"):
        return UnboundedPatchState("free_spatial" if arm == "spatial" else "free_instant")
    raise ValueError(arm)


def checkpoint(arm, seed, tag=TAG):
    return ROOT / "weights" / f"{tag}_{arm}_{seed}.pt"


def origins(dataset, count):
    rows = []
    for record in dataset.rows:
        cap = dataset.arrays[record["file"]].shape[1] - 2*FRAMES
        if cap < 0:
            continue
        starts = np.unique(np.linspace(0, cap, count).round().astype(int))
        rows.extend(dict(record, start=int(offset)) for offset in starts)
    return rows


def stratum_weights(rows):
    keys = pd.DataFrame(rows)[["re", "file"]]
    files_per_condition = keys.groupby("re").file.transform("nunique").to_numpy()
    starts_per_file = keys.groupby("file").file.transform("size").to_numpy()
    weights = 1 / (files_per_condition * starts_per_file)
    return weights / weights.sum()


@torch.inference_mode()
def collect(native, dataset, rows):
    observations = []
    no_corrector = Reference(None)
    with Trajectory(native) as trace:
        for batch in groups(rows, BATCH):
            fields = dataset.load(batch, FRAMES)
            prefix = fields[:, :, :FRAMES].contiguous()
            predicted, raw = trace.issue(no_corrector, None, prefix, 0)
            torch.testing.assert_close(predicted, raw, rtol=0., atol=0.)
            observations.append(torch.stack((prefix, raw, fields[:, :, FRAMES:])).cpu())
    assert trace.calls == 4*len(rows)
    return torch.cat(observations, dim=1), trace.calls


def predict_cached(model, native, prefix, raw):
    draw = SharedDraw(native, prefix, raw)
    base, residual, extra = model.issue(draw, model.prepare(prefix), prefix, 0)
    assert base is raw
    return base + residual + extra


def measures(prediction, target):
    e = prediction - target
    frames = e.square().mean((1, 3, 4))
    mean = e.mean(dim=2, keepdim=True)
    result = dict(mse=frames.mean(1), mean_field=mean.square().mean((1, 2, 3, 4)),
                  within=(e-mean).square().mean((1, 2, 3, 4)),
                  lag1=e.diff(dim=2).square().mean((1, 2, 3, 4)),
                  lag4=(e[:, :, 4:]-e[:, :, :-4]).square().mean((1, 2, 3, 4)))
    for i in range(0, FRAMES, 5):
        result[f"frame_{i+1}_{i+5}"] = frames[:, i:i+5].mean(1)
    return result


@torch.inference_mode()
def validation(model, native, validation_fields, weights):
    scores = []
    for x, b, y in validation_fields.split(BATCH, dim=1):
        scores.append(measures(predict_cached(model, native, x, b), y)["mse"])
    return float(torch.cat(scores).cpu().numpy() @ weights)


def fit(native, train_fields, training_rows, held_fields, held_rows, seeds, *,
        tag=TAG, arms=ARMS, factory=build, objective=None):
    train_fields, held_fields = train_fields.cuda(), held_fields.cuda()
    prob, held_weight = stratum_weights(training_rows), stratum_weights(held_rows)
    for seed in seeds:
        indices = np.random.default_rng(seed).choice(len(training_rows), (STEPS, BATCH), p=prob)
        indices = torch.as_tensor(indices, device="cuda")
        for arm in arms:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = factory(arm).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=1.e-4)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00012)
            trace = []
            for j, batch in enumerate(indices, start=1):
                x, b, y = train_fields[:, batch]
                opt.zero_grad(set_to_none=True)
                error = (predict_cached(model, native, x, b) - y) / UNIT
                loss = error.square().mean() if objective is None else objective(error, arm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
                decay.step()
                if j % CHECK_EVERY == 0:
                    score = validation(model.eval(), native, held_fields, held_weight)
                    if not trace or score < min(row["held_mse"] for row in trace):
                        atomic_save(dict(arm=arm, seed=seed, steps=j, held_mse=score,
                                         backbone=sha(CHECKPOINT), model=model.state_dict()), checkpoint(arm, seed, tag))
                    trace.append(dict(step=j, held_mse=score))
                    model.train()
            pd.DataFrame(trace).to_csv(R / f"{tag}_{arm}_{seed}_curve.csv", index=False)
            print(seed, arm, min(row["held_mse"] for row in trace), flush=True)


def load_one(arm, seed, *, tag=TAG, factory=build):
    path = checkpoint(arm, seed, tag)
    saved = torch.load(path, map_location="cpu")
    assert (saved["arm"], saved["seed"], saved["backbone"]) == (arm, seed, sha(CHECKPOINT))
    model = factory(arm).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved["model"])
    return model


def load_arms(seed):
    models = {arm: load_one(arm, seed) for arm in ARMS}
    models["edited_point"] = arm_with_pointwise_state(models["spatial"])
    models["edited_framewise"] = copy.copy(models["spatial"])
    models["edited_framewise"].arm = "instant"
    return models


@torch.inference_mode()
def score(native, panels, seeds, *, loader=load_arms, replay_arm="spatial"):
    reports, maximum = [], 0.
    for seed in seeds:
        models = loader(seed)
        for role, (rows, fields) in panels.items():
            base = pd.DataFrame(rows)[["re", "file", "start"]].rename(columns={"re": "condition", "start": "origin"})
            data = fields.cuda()
            for arm, model in {**models, "no_corrector": None}.items():
                out = []
                for x, b, y in data.split(BATCH, dim=1):
                    value = b if model is None else predict_cached(model, native, x, b)
                    metric = measures(value, y)
                    out.append(pd.DataFrame({k: v.cpu().numpy() for k, v in metric.items()}))
                reports.append(pd.concat([base, pd.concat(out, ignore_index=True)], axis=1).assign(
                    seed=seed, dataset=role, arm=arm))
            if role == "development":
                x, b, y = data[:, :BATCH]
                spatial = models[replay_arm]
                cached = predict_cached(spatial, native, x, b)
                with Trajectory(native) as trace:
                    live, _ = trace.issue(spatial, spatial.prepare(x), x, 0)
                assert trace.calls == len(x)*4 and live.shape[2] == FRAMES
                torch.testing.assert_close(live, cached, atol=1.e-7, rtol=0.)
                maximum = max(maximum, (live-cached).abs().max().item())
    return pd.concat(reports, ignore_index=True), maximum


def summarize(data, pairs=PAIRS):
    output = []
    data_keys = ["condition", "file", "arm", "origin", "seed", "dataset"]
    fields = [x for x in data.columns if x not in data_keys]
    for role, part in data.groupby("dataset"):
        grouped = part.groupby(data_keys[:3])[fields].mean().unstack()
        for metric in fields:
            table = grouped[metric]
            for arm, control in pairs:
                stats = gain_difference((-table).assign(field_energy=table[control]), arm, control)
                output.append(dict(dataset=role, metric=metric, arm=arm, control=control, **stats))
    return pd.DataFrame(output)


def prepare_panels(native):
    source, held = partitions(Episodes("dipred", "fit"))
    roles = {"fit": (source, 8), "source_selection": (held, 4),
             "development": (Episodes("dipred", "dev"), 4), "historical": (Episodes("dipred", "test"), 4)}
    columns, panels, counts = {}, {}, {}
    for role, (dataset, count) in roles.items():
        rows = origins(dataset, count)
        columns[role] = rows
        fields, counts[role] = collect(native, dataset, rows)
        panels[role] = (rows, fields)
        print(role, len(rows), counts[role], flush=True)
    return columns, panels, counts


def run(seeds):
    native = Native()
    columns, panels, counts = prepare_panels(native)
    fit(native, panels["fit"][1], columns["fit"], panels["source_selection"][1], columns["source_selection"], seeds)
    del panels["fit"]
    scores, replay = score(native, panels, seeds)
    output = R / f"{TAG}_windows.csv.gz"
    scores.to_csv(output, index=False)
    stats = summarize(scores)
    stats.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
             input_frames=FRAMES, output_frames=FRAMES, calls_per_forecast=4,
             frozen_field_calls=counts, max_replay_difference=replay, steps=STEPS, batch=BATCH,
             output=sha(output), starts={key: [(x["file"], x["start"]) for x in rows] for key, rows in columns.items()},
             weights={str(seed): {arm: sha(checkpoint(arm, seed)) for arm in ARMS} for seed in seeds}), indent=2)+"\n")
    print(stats.query('metric=="mse"').round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    run(parser.parse_args().seeds)
