"""Score autonomous rollouts and intervene on a single stored historical window."""
import argparse
import json
import shutil

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH, rollout_rows
from .data import Episodes, groups
from .delayed_history import ARMS, FRAMES, History, LEARNERS, R, TAG, model_for
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .local_pulse_credit import Trajectory
from .matched_full_score import KEYS
from .multiscale_residual_score import NativeOnly
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference

PROBE_TIMES = (40, 100, 160)
DONORS = ("ordered", "shuffled", "recent", "mean", "prefix")
AXES = (1, 2, 3, 4)


def controls(native, dev, seeds, *, tag=TAG, arms=ARMS, loader=model_for):
    base = R/f"{tag}_no_corrector_parts.csv.gz"
    if not base.is_file():
        existing = R/"boundary_phase_training_no_corrector_parts.csv.gz"
        if existing.is_file():
            shutil.copy2(existing, base)
        else:
            vals, _ = rollout_rows(native, dev, NativeOnly())
            save(vals, base, dict(sha256=sha(CHECKPOINT)))
    native_rows = pd.read_csv(base)
    assert len(native_rows) == 144 and native_rows.weight_sha256.eq(sha(CHECKPOINT)).all()
    assert native_rows.batch_size.eq(BATCH).all()
    summary, fixed = [], []
    for seed in seeds:
        merged = native_rows[KEYS+["mse"]].rename(columns={"mse": "no_corrector"})
        finals = {}
        for arm in (*arms, "simple", "parent"):
            _, chosen = loader(native, seed, arm, tag=tag)
            normal = pd.read_csv(outpath(seed, arm, "normal", "parts", tag))
            assert len(normal) == 144 and normal.weight_sha256.eq(chosen["sha256"]).all()
            merged = merged.merge(normal[KEYS+["mse"]].rename(columns={"mse": arm}), on=KEYS, validate="one_to_one")
            if arm == "parent":
                continue
            last, config = loader(native, seed, arm, True, tag)
            final = normal
            if chosen["selected"] != config["steps"]:
                path = outpath(seed, arm, "last", "parts", tag)
                if not path.is_file():
                    vals, _ = rollout_rows(native, dev, last)
                    save(vals, path, config)
                final = pd.read_csv(path)
                assert len(final) == 144 and final.weight_sha256.eq(config["sha256"]).all()
            finals[arm] = final.groupby(["condition", "file", "lo", "hi"]).mse.mean()
        for (lo, hi), table in merged.groupby(["lo", "hi"]):
            by_re = aggregate(table, ["no_corrector", *arms, "simple", "parent"])
            for condition, values in [("equal_Re", by_re.mean()), *by_re.iterrows()]:
                summary.append(dict(seed=seed, lo=lo, hi=hi, condition=condition, **values.to_dict()))
        for (lo, hi), table in pd.DataFrame(finals).groupby(level=["lo", "hi"]):
            for control in ("field", "shuffled", "simple"):
                rows = (-table).assign(field_energy=table[control])
                fixed.append(dict(seed=seed, lo=lo, hi=hi, candidate="ordered", control=control,
                                  **gain_difference(rows, "ordered", control)))
    pd.DataFrame(summary).to_csv(R/f"{tag}_primary.csv", index=False)
    pd.DataFrame(fixed).to_csv(R/f"{tag}_fixed_paired.csv", index=False)


def losses(issues, target):
    error = issues-target
    return torch.stack((error.square().mean(AXES),
                        (error[:, :, 4:]-error[:, :, :-4]).square().mean(AXES)), dim=1)


@torch.inference_mode()
def probe(native, dev, seed):
    model, meta = model_for(native, seed, "ordered", last=True)
    rows = []
    cases = dev.cases(200, "dev")
    with Trajectory(native) as trace:
        for batch in groups(cases, BATCH):
            seq = dev.load(batch, 200)
            prefix = seq[:, :, :FRAMES].contiguous()
            h = prefix
            ctx = model.prepare(prefix)
            branched = model.prepare(prefix.repeat(len(DONORS), 1, 1, 1, 1))
            keys = [dict(seed=seed, file=c["file"], condition=c["re"], origin=c["start"]) for c in batch]
            for t in range(0, 200, FRAMES):
                if t not in PROBE_TIMES:
                    h, _ = trace.issue(model, ctx, h, t)
                    continue
                trace.stages.clear()
                raw, a, b = model.core.issue(native, ctx.core, h, t)
                assert trace.stages == [99, 66, 33, 0]
                older = ctx.older
                donors = (older, model.donor(older, h, t, "shuffled"), h,
                          older.mean(2, keepdim=True).expand_as(older), prefix)
                deltas = [model.read_delta(ctx.core, h, raw, a+b, donor) for donor in donors]
                releases = [(raw+a+(b+delta)).contiguous() for delta in deltas]
                # In each child, the donor is the original recent window. Only
                # its immediate history changes due to the parent's intervention.
                child_ctx = History(branched.core, h.repeat(len(DONORS), 1, 1, 1, 1))
                children, child_raw = trace.issue(model, child_ctx, torch.cat(releases).contiguous(), t+FRAMES)
                y = seq[:, :, t+FRAMES:t+2*FRAMES]
                y2 = seq[:, :, t+2*FRAMES:t+3*FRAMES]
                origins = losses(child_raw.split(len(batch))[0], y2)
                for mode, issue, following, raw_following, delta in zip(
                        DONORS, releases, children.split(len(batch)), child_raw.split(len(batch)), deltas):
                    stats = torch.cat((losses(issue, y), losses(following, y2), losses(raw_following, y2),
                                       origins, (issue-releases[0]).square().mean(AXES)[:, None],
                                       delta.square().mean(AXES)[:, None]), dim=1)
                    for key, values in zip(keys, stats.cpu().tolist()):
                        cols = ("mse", "four_frame_mse", "next_mse", "next_four_frame_mse",
                                "next_native_mse", "next_native_four_frame_mse", "nominal_native_mse",
                                "nominal_native_four_frame_mse", "change_msq", "branch_msq")
                        rows.append(dict(**key, t=t, donor=mode, **dict(zip(cols, values))))
                ctx.older = h
                h = releases[0]
        expected = len(cases)*4*(200//FRAMES+len(PROBE_TIMES)*len(DONORS))
        assert trace.calls == expected
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(dict(
        sample_denoiser_calls=expected, cases=len(cases), times=PROBE_TIMES, donors=DONORS,
        checkpoint=meta["sha256"], step=meta["selected"], deployment_extra_calls=0), indent=2)+"\n")
    result = pd.DataFrame(rows)
    result.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz", index=False)
    pooled = []
    indexed = pd.concat((result.assign(window="all"), result.assign(window=result.t.astype(str))))
    for window, group in indexed.groupby("window"):
        for metric in ("mse", "four_frame_mse", "next_mse", "next_four_frame_mse", "next_native_mse"):
            tab = group.groupby(["condition", "file", "donor"])[metric].mean().unstack("donor")
            for control in DONORS[1:]:
                test = (-tab).assign(field_energy=tab[control])
                pooled.append(dict(seed=seed, window=window, metric=metric, candidate="ordered", control=control,
                                   **gain_difference(test, "ordered", control)))
    final = pd.DataFrame(pooled)
    final.to_csv(R/f"{TAG}_{seed}_probe_paired.csv", index=False)
    print(final.query('window=="all"').round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "score", "summary", "probe", "runtime"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    args = p.parse_args()
    native, dev = Native(), Episodes("dipred", "dev")
    if args.task in ("all", "score"):
        for seed in args.seeds:
            score(native, dev, seed, TAG, LEARNERS, model_for)
    if args.task in ("all", "summary"):
        summarize(args.seeds, TAG, LEARNERS, model_for)
        controls(native, dev, args.seeds)
    if args.task in ("all", "probe"):
        for seed in args.seeds:
            probe(native, dev, seed)
    if args.task in ("all", "runtime"):
        for seed in args.seeds:
            runtime(native, dev, seed, TAG, LEARNERS, model_for)
