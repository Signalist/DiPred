"""Pair closed-loop MSE and signed window changes for the spatial quadrature study."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, groups
from .prefix_state_summary import baseline
from .residual_change_data import segments
from .simple_res_correspondence_score import load as official
from .simple_res_dynamics import issue
from .simple_res_pool_long import paths as official_paths
from .spatial_fourier_feedback import ARMS, BUDGET, R, TAG, carrier, load, paths, release, stem
from .spatial_fourier_residual import analyze, synthesize

KEYS = ["condition", "file", "origin"]
CHANGE_VALUES = ["change_mse", "change_direct", "change_target", "same_history_direct",
                 "same_history_prop", "same_history_actual"]


def file_levels(frame, fields):
    files = frame.groupby(["condition", "file"])[fields].mean()
    return files, files.groupby(level=0).mean()


def bootstrap(files):
    rng = np.random.default_rng(20261202)
    replicas = []
    for _, group in files.groupby(level=0):
        values = group[["mse", "mse_ref"]].to_numpy()
        indices = rng.integers(len(values), size=(10000, len(values)))
        replicas.append(values[indices].mean(axis=1))
    alt, ref = np.mean(replicas, axis=0).T
    return np.percentile(100 * (1 - alt / ref), [2.5, 97.5])


def pair(extra):
    summary, paired_files, effects = [], [], []
    cohort = "extra" if extra else "dev"
    cases = [(arm, "normal") for arm in ARMS]
    if not extra:
        cases += [("phase", action) for action in ("reset", "reverse", "no_phase")]
    for seed in (42, 7):
        scores = {name: baseline(name, seed, extra) for name in ("simple", "pool_fixed", "no_corrector")}
        changes = {}
        for arm, mode in cases:
            name = arm if mode == "normal" else f"{arm}@{mode}"
            tag = stem(arm, seed, extra, mode)
            scores[name] = pd.read_csv(R / f"{tag}_parts.csv.gz")
            parts = scores[name]
            np.testing.assert_allclose(parts.mse, parts.constant + parts.evolving + parts.within, rtol=2.e-10)
            changes[name] = pd.read_csv(R / f"{tag}_changes.csv.gz")
        for control, reference in scores.items():
            if control == "phase":
                continue
            keys = KEYS + ["lo", "hi"]
            matched = scores["phase"].merge(reference[keys + ["mse", "within"]], on=keys,
                                             suffixes=("", "_ref"), validate="one_to_one")
            for (lo, hi), group in matched.groupby(["lo", "hi"]):
                assert len(group) == (36 if extra else 24)
                files, levels = file_levels(group, ["mse", "mse_ref", "within", "within_ref"])
                if (lo, hi) == (21, 200):
                    paired_files.append(files.assign(seed=seed, control=control).reset_index())
                for re, values in [("equal_Re", levels.mean()), *levels.iterrows()]:
                    local = files if re == "equal_Re" else files.xs(re)
                    summary.append(dict(seed=seed, control=control, lo=lo, hi=hi, condition=re,
                                        gain_pct=100*(1-values.mse/values.mse_ref),
                                        within_pp=100*(values.within_ref-values.within)/values.mse_ref,
                                        mse=values.mse, ref_mse=values.mse_ref,
                                        files=len(local), better=int((local.mse < local.mse_ref).sum())))
        for control, reference in changes.items():
            keys = KEYS + ["t"]
            matched = changes["phase"].merge(reference[keys + CHANGE_VALUES], on=keys,
                                              suffixes=("", "_ref"), validate="one_to_one")
            assert len(matched) == len(changes["phase"]) == len(reference) == (324 if extra else 456)
            segments = [(21, 40), (41, 80), (21, 200), (161, 200)]
            if not extra:
                segments.append((201, 400))
            for lo, hi in segments:
                eligible = matched[(matched.t >= lo-1) & (matched.t < hi)]
                _, levels = file_levels(eligible, CHANGE_VALUES + [name+"_ref" for name in CHANGE_VALUES])
                for re, v in [("equal_Re", levels.mean()), *levels.iterrows()]:
                    effects.append(dict(seed=seed, control=control, condition=re, lo=lo, hi=hi,
                        change_mse=v.change_mse, ref_change_mse=v.change_mse_ref,
                        target_mse=v.change_target, ref_target_mse=v.change_target_ref,
                        gain_change_pct=100*(1-v.change_mse/v.change_mse_ref),
                        change_explained_pct=100*(1-v.change_mse/v.change_target),
                        gain_vs_direct_change_pct=100*(1-v.change_mse/v.change_direct),
                        ref_gain_vs_direct_change_pct=100*(1-v.change_mse_ref/v.change_direct_ref),
                        blend_same_history_pct=100*(1-v.same_history_actual/v.same_history_direct),
                        proposal_same_history_pct=100*(1-v.same_history_prop/v.same_history_direct)))
    paired = []
    for control, group in pd.concat(paired_files).groupby("control"):
        files, levels = file_levels(group, ["mse", "mse_ref"])
        assert len(group) == 24 and len(files) == 12
        v = levels.mean()
        lo, hi = bootstrap(files)
        paired.append(dict(control=control, gain_pct=100*(1-v.mse/v.mse_ref), lo_pct=lo, hi_pct=hi,
                           files=len(files), better=int((files.mse < files.mse_ref).sum())))
    for rows, suffix in ((summary, "summary"), (effects, "changes"), (paired, "paired")):
        pd.DataFrame(rows).to_csv(R / f"{TAG}_{cohort}_{suffix}.csv", index=False)
    print(cohort, pd.DataFrame(paired).round(4).to_string(index=False), flush=True)


@torch.inference_mode()
def segment_changes(native, ds):
    records = []
    for seed in (42, 7):
        for arm in ARMS:
            net, digest = load(native, arm, seed)
            for cases in groups(ds.cases(200, "dev"), 4):
                samples = ds.load(cases, 200)
                history, state = samples[:, :, :20].contiguous(), None
                previous = None
                for t in range(0, 200, 20):
                    history, state, (direct, proposal, raw) = release(native, net, history, state, arm)
                    truth = samples[:, :, 20+t:40+t]
                    target = segments(truth-raw)
                    estimated, baseline_direct = segments(state), segments(direct)
                    parts = {"within": [value.diff(dim=2) for value in (target, estimated, baseline_direct)]}
                    if previous is not None:
                        parts["boundary"] = [now[:, :, :1]-old[:, :, -1:] for now, old in
                                             zip((target, estimated, baseline_direct), previous)]
                        parts["corresponding"] = [now-old for now, old in
                                                  zip((target, estimated, baseline_direct), previous)]
                    fields = ("change_mse", "direct_mse", "target_energy", "estimate_energy", "signed_dot")
                    for scale, (label, prediction, local) in parts.items():
                        squared = [(label-prediction).square(), (label-local).square(),
                                   label.square(), prediction.square(), label*prediction]
                        raw_scores = torch.stack([value.mean((1, 2, 3, 4)) for value in squared], dim=1)
                        for case, scores in zip(cases, raw_scores.cpu().tolist()):
                            records.append(dict(seed=seed, arm=arm, t=t, origin=case["start"],
                                condition=case["re"], file=case["file"], scale=scale,
                                weight_sha256=digest, **dict(zip(fields, scores))))
                    previous = target, estimated, baseline_direct
    data = pd.DataFrame(records)
    data.to_csv(R / f"{TAG}_segment_changes.csv.gz", index=False)
    summary = []
    for (seed, scale, arm), group in data.query("20<=t<200").groupby(["seed", "scale", "arm"]):
        _, by_re = file_levels(group, list(fields))
        for re, values in [("equal_Re", by_re.mean()), *by_re.iterrows()]:
            summary.append(dict(seed=seed, arm=arm, scale=scale, condition=re,
                change_mse=values.change_mse, direct_mse=values.direct_mse,
                target_energy=values.target_energy, explained_pct=100*(1-values.change_mse/values.target_energy),
                gain_vs_direct_pct=100*(1-values.change_mse/values.direct_mse),
                signed_cos=values.signed_dot/(values.target_energy*values.estimate_energy)**.5))
    table = pd.DataFrame(summary)
    table.to_csv(R / f"{TAG}_segment_changes_summary.csv", index=False)
    print(table.query('condition=="equal_Re"').round(4).to_string(index=False), flush=True)


def audit(native, ds):
    assert all(not param.requires_grad for param in native.net.parameters())
    prefix = ds.load(ds.cases(200, "dev")[:1], 40)
    first = prefix[:, :, :20].contiguous()
    test = torch.randn(first.shape, generator=torch.Generator().manual_seed(79)).to(first)
    reconstructed = synthesize(analyze(test))
    torch.testing.assert_close(reconstructed, test, atol=2.e-6, rtol=1.e-6)
    # The sine taper gives a quadrature field antisymmetric about the x midline.
    x = torch.arange(test.shape[-1], device=test.device, dtype=test.dtype)
    even = ((x-(x.numel()-1)/2)/x.numel()).square().expand_as(test)
    amp, phase = carrier(even)
    torch.testing.assert_close(amp, amp.flip(-1), atol=1.e-6, rtol=1.e-5)
    torch.testing.assert_close(phase, -phase.flip(-1), atol=1.e-6, rtol=1.e-5)
    assert float(phase.norm()) > 0
    rows = []
    for seed in (42, 7):
        calls = []

        def measure(_, args):
            if len(calls) % 4 == 0:
                assert args[0].count_nonzero() == 0
            calls.append(int(args[1][0]))

        net, digest = load(native, "phase", seed)
        hook = native.net.net.register_forward_pre_hook(measure)
        try:
            first_release, state, (direct, proposal, raw) = release(native, net, first, None, "phase")
            assert torch.equal(state, direct) and torch.equal(direct, proposal)
            assert torch.equal(first_release, raw + direct)
            # Independent leaves isolate the state edge from the path through the published velocity.
            history_input = first_release.detach().requires_grad_()
            state_input = state.detach().requires_grad_()
            second, *_ = release(native, net, history_input, state_input, "phase")
            velocity_gradient, state_gradient = torch.autograd.grad((second-prefix[:, :, 40:]).square().mean(),
                                                                    (history_input, state_input))
        finally:
            hook.remove()
        assert calls == [99, 66, 33, 0] * 2
        assert min(velocity_gradient.norm(), state_gradient.norm()) > 0
        budget = {42: 84384, 7: 84944}[seed]
        simple, pool = (torch.load(official_paths(arm, seed)[1], map_location="cpu")
                        for arm in ("simple", "pool_fixed"))
        expected_schedule = [simple["config"]["first_schedule"], simple["config"]["extra_schedule"]]
        assert expected_schedule == [pool["config"]["first_schedule"], pool["config"]["extra_schedule"]]
        assert simple["step"] == pool["step"] == BUDGET and simple["calls"] == pool["calls"] == budget
        info = {}
        for arm in ARMS:
            saved, resume, curve = paths(arm, seed)
            checkpoint = torch.load(resume, map_location="cpu")
            chosen = torch.load(saved, map_location="cpu")
            config = checkpoint["config"]
            assert checkpoint["calls"] == budget and checkpoint["step"] == BUDGET and checkpoint["optimizer"]["state"]
            assert config["schedule"] == expected_schedule
            assert config["params"] == 3042 and config["backbone"] == sha(CHECKPOINT)
            assert config["source"] == sha(Path(__file__).with_name("spatial_fourier_feedback.py"))
            assert config["transform"] == sha(Path(__file__).with_name("spatial_fourier_residual.py"))
            line = pd.read_csv(curve)
            assert len(line) == 6 and np.isfinite(line[["loss", "grad"]]).all().all() and (line.grad > 0).all()
            assert chosen["step"] == line.loc[line.mse.idxmin(), "step"]
            info[arm] = dict(selected_step=chosen["step"], mse=chosen["mse"], calls=budget,
                             weight_sha256=sha(saved), checkpoint_bytes=saved.stat().st_size,
                             parameter_bytes=3042*4, training_seconds=checkpoint["seconds"])
        rows.append(dict(seed=seed, weight_sha256=digest, denoising_labels=calls,
                         overlap_reconstruction_max_abs=float((reconstructed-test).abs().max()),
                         velocity_gradient=float(velocity_gradient.norm()), state_gradient=float(state_gradient.norm()),
                         state_bytes=state.numel()*state.element_size(), matched_schedule=expected_schedule, arms=info))
    (R / f"{TAG}_audit.json").write_text(json.dumps(rows, indent=2) + "\n")


@torch.inference_mode()
def cost(native, ds):
    heads = {arm: load(native, arm, 42)[0] for arm in ARMS}
    original = {name: official(f"long_{name}", 42, native)[0] for name in ("simple", "pool_fixed")}
    start = ds.load(ds.cases(200, "dev")[:1], 0).contiguous()

    def rollout(name):
        released, state = start, None
        for _ in range(10):
            if name in heads:
                released, state, _ = release(native, heads[name], released, state, name)
            else:
                released, _ = issue(original[name], native, released, "simple")
        return released

    names = [*original, *heads]
    for name in names:
        for _ in range(3):
            rollout(name)
    rows = []
    for repeat in range(15):
        i = repeat % len(names)
        for name in names[i:] + names[:i]:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start_event.record()
            output = rollout(name)
            end_event.record()
            end_event.synchronize()
            rows.append(dict(arm=name, repeat=repeat, h200_ms=start_event.elapsed_time(end_event),
                             extra_peak_mib=(torch.cuda.max_memory_allocated()-before)/2**20,
                             params=3042, parameter_bytes=3042*4, device=torch.cuda.get_device_name()))
            del output
    table = pd.DataFrame(rows)
    table.to_csv(R / f"{TAG}_runtime.csv", index=False)
    print(table.groupby("arm").median(numeric_only=True).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("pair", "segments", "audit", "cost"))
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    if args.task == "pair":
        pair(args.extra)
    else:
        functions = {"segments": segment_changes, "audit": audit, "cost": cost}
        functions[args.task](Native(), Episodes("dipred", "dev"))
