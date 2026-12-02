"""Replay five-frame residual propagation and prefix-error models on their own development trajectories."""
import argparse

import pandas as pd
import torch

from flow import Native, sha
from .contrast_evolution_score import components
from .data import Episodes, ROOT
from .metrics import record
from .prefix_innovation_wave import Wave, descriptors, features, short_model, paths as wave_paths
from .residual_change_data import expand, observe, segments
from .segment_propagation import ARMS, paths, release
from .simple_res_correspondence import Correspondence
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE
from .simple_res_dynamics_score import PERIODS

RESULTS = ROOT / "results"
PREFIX_ARMS = ("signed", "amplitude", "raw", "initial_only", "current_only")


def load_policy(native, family, arm, seed, width):
    if family == "segment":
        selected, resume, _ = paths(arm, seed)
        assert torch.load(resume, map_location="cpu")["step"] == 960
        model = Correspondence(seed, "pool_fixed", native.std).cuda()
    else:
        selected, resume, _ = wave_paths(arm, seed, width)
        assert torch.load(resume, map_location="cpu")["step"] == 640
        model = Wave(width).to(device="cuda", memory_format=torch.channels_last)
    ck = torch.load(selected, map_location="cpu")
    model.load_state_dict(ck["model"])
    model.eval()
    if family == "segment":
        return (model,), sha(selected)
    pool, pool_sha = load("long_pool_fixed", seed, native)
    assert pool_sha == ck["config"]["pool"]
    short = short_model(seed) if arm != "raw" else None
    return (pool.eval(), short, model), sha(selected)


def prefix_release(models, native, h, initial, window, arm):
    pool, short, wave = models
    q, x = observe(pool, native, h)
    past = segments(h)
    if arm == "raw":
        a, b, c, d = past.unbind(2)
        even = ((d-c)-(b-a))/(2*SCALE)
        odd = (d-a)/(2*SCALE)
        now = torch.cat((torch.zeros_like(even), torch.zeros_like(odd), even, odd), 1)
    else:
        now = descriptors(short, past)
    if initial is None:
        initial = now
    age = x.new_full((len(h), 1, *h.shape[-2:]), 1/(window+1))
    add = wave(features(x, initial, now, age, arm))
    return (q + SCALE*expand(add)).contiguous(), initial


def name(family, arm, seed, width, action, extra):
    model = "segment_propagation_" + arm if family == "segment" else f"prefix_innovation_replay_{arm}_w{width}"
    return f"{model}_{seed}_{action}_{'extra' if extra else 'dev'}"


@torch.inference_mode()
def evaluate(native, ds, family, arm, seed, width, action, extra):
    models, digest = load_policy(native, family, arm, seed, width)
    horizon = 200 if extra else 400
    cases = [dict(r, start=o) for r in ds.rows for o in (100, 300, 500)] if extra else ds.cases(400, "dev")
    calls, windows, parts, dynamics = [], [], [], []
    def count(_, args):
        if not calls:
            assert args[0].count_nonzero() == 0
        calls.append(int(args[1][0]))
    hook = native.net.net.register_forward_pre_hook(count)
    try:
        for case in cases:
            seq = ds.load([case], horizon)
            h = seq[:, :, :20].contiguous()
            state, errors, previous = None, [], None
            for t in range(0, horizon, 20):
                calls.clear()
                if family == "segment":
                    h, state, (point, direct, gate, corrections) = release(models[0], native, h, state, arm, action)
                else:
                    h, state = prefix_release(models, native, h, state, t//20, arm)
                assert calls == [99, 66, 33, 0] and h.isfinite().all()
                truth = seq[:, :, 20+t:40+t]
                record(windows, "dipred", seed, "dev", arm, [case], t, h, truth)
                errors.append(h-truth)
                if family == "segment":
                    for j in range(0, 20, 5):
                        take = slice(j, j+5)
                        actual, estimate, naive = truth[:, :, take]-point[:, :, take], corrections[:, :, take], direct[:, :, take]
                        if previous is not None:
                            old_true, old_est, old_direct = previous
                            target = actual-old_true
                            change_err = target-(estimate-old_est)
                            direct_err = target-(naive-old_direct)
                            dynamics.append(dict(file=case["file"], condition=case["re"], origin=case["start"], t=t+j,
                                error_change=float(change_err.square().mean()), direct_change=float(direct_err.square().mean()),
                                persistence_change=float(target.square().mean()), gate_abs=float(gate[:, :, take].abs().mean())))
                        previous = actual, estimate, naive
            for lo, hi in PERIODS:
                if hi <= horizon:
                    parts.append(dict(file=case["file"], condition=case["re"], origin=case["start"], lo=lo, hi=hi,
                                      **components(errors[(lo-1)//20:hi//20])))
    finally:
        hook.remove()
    stem = name(family, arm, seed, width, action, extra)
    for kind, data in (("windows", windows), ("parts", parts), ("dynamics", dynamics)):
        if data:
            pd.DataFrame(data).assign(weight_sha256=digest).to_csv(RESULTS / f"{stem}_{kind}.csv.gz", index=False)
    print(stem, flush=True)


def comparisons(family):
    if family == "prefix":
        return [("signed", b) for b in ("simple", "pool_fixed", "raw", "amplitude", "initial_only", "current_only")]
    return [("ordered", b) for b in ("no_corrector", "simple", "pool_fixed", "mean", "clear", "ordered@mean",
                                       "ordered@reverse", "ordered@reset_window")]


def summarize(family, extra):
    records = []
    cohort = "extra" if extra else "dev"
    for seed in (42, 7):
        refs = {}
        for arm in ("no_corrector", "simple", "pool_fixed"):
            if extra:
                stem = "no_corrector_0" if arm == "no_corrector" else f"long_{arm}_{seed}"
                refs[arm] = pd.read_csv(RESULTS / f"simple_res_pool_origins_{stem}.csv.gz")
            else:
                stem = "no_corrector_0" if arm == "no_corrector" else f"long_{arm}_{seed}"
                d = pd.read_csv(RESULTS / f"simple_res_correspondence_{stem}_windows.csv.gz")
                refs[arm] = pd.concat([d[(d.t >= lo-1) & (d.t < hi)].groupby(["condition","file","origin"]).mse.mean()
                                       .reset_index().assign(lo=lo, hi=hi) for lo, hi in PERIODS])
        pairs = comparisons(family)
        for a in dict.fromkeys(k for pair in pairs for k in pair):
            if a in refs:
                continue
            arm, _, action = a.partition("@")
            stem = name(family, arm, seed, 16, action or "trained", extra)
            refs[a] = pd.read_csv(RESULTS / f"{stem}_parts.csv.gz")
        for a, b in pairs:
            keys = ["condition", "file", "origin", "lo", "hi"]
            both = refs[a].merge(refs[b][keys+["mse"]], on=keys, suffixes=("", "_ref"), validate="one_to_one")
            for (lo, hi), block in both.groupby(["lo", "hi"]):
                assert len(block) == (36 if extra else 24)
                f = block.groupby(["condition", "file"])[["mse","mse_ref"]].mean()
                by = f.groupby(level=0).mean()
                for cond, row in [("equal_Re", by.mean()), *by.iterrows()]:
                    files = f if cond == "equal_Re" else f.xs(cond)
                    records.append(dict(arm=a, control=b, seed=seed, lo=lo, hi=hi, condition=cond,
                        mse=row.mse, ref_mse=row.mse_ref, gain_pct=100*(1-row.mse/row.mse_ref),
                        better=int((files.mse < files.mse_ref).sum()), files=len(files)))
    tag = "segment_propagation" if family == "segment" else "prefix_innovation_replay"
    pd.DataFrame(records).to_csv(RESULTS / f"{tag}_{cohort}_summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["score", "summary"])
    p.add_argument("family", choices=["segment", "prefix"])
    p.add_argument("--arms", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    if a.task == "summary":
        summarize(a.family, a.extra)
    else:
        native, ds = Native(), Episodes("dipred", "dev")
        for seed in a.seeds:
            for arm in a.arms or (ARMS if a.family == "segment" else PREFIX_ARMS):
                actions = ("trained", "mean", "reverse", "reset_window") if arm == "ordered" else ("trained",)
                for action in actions:
                    evaluate(native, ds, a.family, arm, seed, 16, action, a.extra)
