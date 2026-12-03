"""Score independent releases and intervene on attention at identical histories."""
import argparse
from contextlib import ExitStack
import json

import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH, rollout_rows
from .data import Episodes, groups
from .full_residual import draw
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .local_pulse_credit import Trajectory
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .temporal_difference_attention import ARMS, FRAMES, LEARNERS, R, TAG, model_for
from .transport_split_score import METRICS, PULSES, measurements

KEYS = ["condition", "file", "origin", "lo", "hi"]
PROBE_ARMS = (*ARMS, "uniform")


def fixed_scores(native, dev, seed):
    naked = pd.read_csv(R / "boundary_phase_training_no_corrector_parts.csv.gz")
    assert len(naked) == 144 and naked.weight_sha256.eq(sha(CHECKPOINT)).all()
    naked.to_csv(R / f"{TAG}_no_corrector_parts.csv.gz", index=False)
    paired = naked[KEYS + ["mse"]].rename(columns={"mse": "no_corrector"})
    for arm in (*ARMS, "simple", "parent"):
        model, meta = model_for(native, seed, arm, last=True)
        dirname = outpath(seed, arm, "normal", "parts", TAG)
        rollout = pd.read_csv(dirname)
        if not rollout.weight_sha256.eq(meta["sha256"]).all():
            dirname = outpath(seed, arm, "last", "parts", TAG)
            if not dirname.exists():
                parts, _ = rollout_rows(native, dev, model)
                save(parts, dirname, meta)
            rollout = pd.read_csv(dirname)
        assert len(rollout) == 144 and rollout.weight_sha256.eq(meta["sha256"]).all()
        paired = paired.merge(rollout[KEYS + ["mse"]].rename(columns={"mse": arm}),
                              on=KEYS, validate="one_to_one")
    groups, pairs = [], []
    for (lo, hi), frame in paired.groupby(["lo", "hi"]):
        formats = aggregate(frame, ["no_corrector", *ARMS, "simple", "parent"])
        for re, values in [("equal_Re", formats.mean()), *formats.iterrows()]:
            groups.append(dict(seed=seed, condition=re, lo=lo, hi=hi, **values.to_dict()))
        grouped = frame.groupby(["condition", "file"])[["no_corrector", *ARMS, "simple", "parent"]].mean()
        for control in ("no_corrector", "fixed", "field", "simple", "parent"):
            losses = (-grouped).assign(field_energy=grouped[control])
            pairs.append(dict(seed=seed, lo=lo, hi=hi, candidate="ordered", control=control,
                              **gain_difference(losses, "ordered", control)))
    summary = pd.DataFrame(pairs)
    summary.to_csv(R / f"{TAG}_{seed}_fixed_paired.csv", index=False)
    pd.DataFrame(groups).to_csv(R / f"{TAG}_{seed}_primary.csv", index=False)
    print(summary.query("lo == 21 and hi == 200").round(6).to_string(index=False), flush=True)


def route_summary(block, state, count):
    q, k, _ = block.tokens(F.silu(block.spatial(state)), count).unbind(0)
    t = torch.arange(FRAMES, device=state.device)
    gap = (t[:, None] - t).abs()
    denominator = q.shape[-1]**.5
    result = []
    for x, y in ((block.rotate(q), block.rotate(k)), (q, k)):
        weights = ((x @ y.transpose(-1, -2)) / denominator).softmax(-1)
        values = torch.stack(((weights * gap).sum(-1), (weights * (gap > 4)).sum(-1),
                              weights.diagonal(dim1=-2, dim2=-1),
                              .5 * (weights - 1. / FRAMES).abs().sum(-1)), -1)
        result.append(values.reshape(count, -1, 4).mean(1))
    return torch.cat(result, dim=1)


def average_donors(block, args, _):
    state, count = args
    local = F.silu(block.spatial(state))
    values = block.project(local)[:, -state.shape[1]:].unflatten(0, (count, FRAMES))
    delta = values.mean(1, keepdim=True) - values
    return state + local + delta.flatten(0, 1)


@torch.inference_mode()
def probe(native, dev, seed):
    cases = dev.cases(200, "dev")
    model, meta = model_for(native, seed, "ordered", last=True)
    nets, features, geometry, records = model.blocks, [], [], []

    def capture_decoder(_, args):
        if len(features) == 1:
            features[0] = args[0]
        else:
            features.append(args[0])

    def capture_attention(_, args):
        geometry.append(route_summary(nets[-1], args[0], args[1]).cpu())

    with Trajectory(native) as trajectory:
        for batch in groups(cases, BATCH):
            seq = dev.load(batch, 200)
            h = seq[:, :, :FRAMES].contiguous()
            ctx = model.prepare(h)
            common = model.prepare(h.repeat(len(PROBE_ARMS), 1, 1, 1, 1))
            keys = [dict(seed=seed, file=c["file"], condition=c["re"], origin=c["start"]) for c in batch]
            for t in range(0, 200, FRAMES):
                if t not in PULSES:
                    h, _ = trajectory.issue(model, ctx, h, t)
                    continue
                features.clear()
                trajectory.stages.clear()
                hook = native.net.net.out.register_forward_pre_hook(capture_decoder)
                try:
                    raw = draw(native, h)
                finally:
                    hook.remove()
                assert trajectory.stages == [99, 66, 33, 0] and features[0].shape[1] == 48
                releases = []
                for arm in PROBE_ARMS:
                    for block in nets:
                        block.arm = arm if arm != "uniform" else "field"
                    with ExitStack() as hooks:
                        if arm == "ordered":
                            hooks.callback(nets[-1].register_forward_pre_hook(capture_attention).remove)
                        if arm == "uniform":
                            for block in nets:
                                hooks.callback(block.register_forward_hook(average_donors).remove)
                        a, b = model(ctx, h, raw, t, features[0])
                    releases.append((raw + a + b).contiguous())
                for block in nets:
                    block.arm = "ordered"
                child, _ = trajectory.issue(model, common, torch.cat(releases), t + FRAMES)
                current_y = seq[:, :, t + FRAMES:t + 2 * FRAMES]
                next_y = seq[:, :, t + 2 * FRAMES:t + 3 * FRAMES]
                for scope, pack, y in (("current", releases, current_y), ("next", child.split(len(batch)), next_y)):
                    for arm, prediction in zip(PROBE_ARMS, pack):
                        for key, loss in zip(keys, measurements(prediction, y).tolist()):
                            records.append(dict(**key, t=t, scope=scope, arm=arm, **dict(zip(METRICS, loss))))
                geometry[-1] = [dict(**key, t=t, **dict(zip((
                    "ordered_mean_gap", "ordered_gap_over_4_probability", "ordered_diagonal_probability",
                    "ordered_weight_distance_from_uniform",
                    "unrotated_mean_gap", "unrotated_gap_over_4_probability", "unrotated_diagonal_probability",
                    "unrotated_weight_distance_from_uniform",
                ), v))) for key, v in zip(keys, geometry[-1].tolist())]
                h = releases[0]
        expected = len(cases) * 4 * (200 // FRAMES + len(PULSES) * len(PROBE_ARMS))
        assert trajectory.calls == expected
    frame = pd.DataFrame(records)
    frame.to_csv(R / f"{TAG}_{seed}_probe_files.csv.gz", index=False)
    pd.DataFrame([v for g in geometry for v in g]).to_csv(R / f"{TAG}_{seed}_probe_attention.csv", index=False)
    (R / f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(dict(
        seed=seed, cases=len(cases), arms=PROBE_ARMS, pulses=PULSES, sample_denoiser_calls=expected,
        checkpoint=meta["sha256"], step=meta["selected"]), indent=2) + "\n")
    results = []
    combined = pd.concat((frame.assign(window="all"), frame.assign(window=frame.t.astype(str))))
    for (scope, window), part in combined.groupby(["scope", "window"]):
        for metric in METRICS:
            values = part.groupby(["condition", "file", "arm"])[metric].mean().unstack("arm")
            for control in PROBE_ARMS[1:]:
                costs = (-values).assign(field_energy=values[control])
                results.append(dict(seed=seed, scope=scope, window=window, metric=metric, control=control,
                                    **gain_difference(costs, "ordered", control)))
    scores = pd.DataFrame(results)
    scores.to_csv(R / f"{TAG}_{seed}_probe_paired.csv", index=False)
    print(scores.query('window == "all"').round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("all", "score", "summary", "probe", "runtime"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    args = parser.parse_args()
    native, dev = Native(), Episodes("dipred", "dev")
    if args.task in ("all", "score"):
        for seed in args.seeds:
            score(native, dev, seed, TAG, LEARNERS, model_for)
    if args.task in ("all", "summary"):
        summarize(args.seeds, TAG, LEARNERS, model_for)
        for seed in args.seeds:
            fixed_scores(native, dev, seed)
    if args.task in ("all", "probe"):
        for seed in args.seeds:
            probe(native, dev, seed)
    if args.task in ("all", "runtime"):
        for seed in args.seeds:
            runtime(native, dev, seed, TAG, LEARNERS, model_for)
