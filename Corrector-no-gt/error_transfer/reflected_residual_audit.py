"""Verify closed-loop gradients, fixed-step scores and deployed costs for reflection training."""

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .boundary_supervision import release
from .data import Episodes
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference
from .phase_child_observer import keys
from .reflected_residual_training import ARMS, R, TAG, final, paths, physical_examples, score
from .transverse_reflection import reflect


def gradient_audit(native, source, seed):
    batch = source.cases(40, "fit", seed)[:2]
    truth = physical_examples(source.load(batch, 40), np.array((False, True)))
    prefix = truth[:, :, :20].contiguous()
    rows = []
    for arm in ("ordered_reflected", "independent_reflected", "matched_simple_reflected"):
        model, _ = final(native, seed, arm)
        ctx = model.prepare(prefix)
        with Trajectory(native) as trace:
            first, _ = trace.issue(model, ctx, prefix, 0)
            child, _ = trace.issue(model, ctx, first, 20)
            loss = (child-truth[:, :, 40:60]).square().mean()
            gradient, = torch.autograd.grad(loss, (first,))
            assert trace.calls==16 and gradient.isfinite().all()
        details = gradient.flatten(1).norm(dim=1).tolist()
        assert min(details)>0.
        rows.append(dict(arm=arm, regular=details[0], reflected=details[1], sample_denoiser_calls=trace.calls))
    return rows


def gradient_alignment(native, source, seed):
    model, digest, _ = load(native, "ordered", seed)
    parameters = tuple(model.parameters())
    selected = keys(source, "fit", seed)
    by_regime = {}
    for first, last in zip(selected[::2], selected[1::2]):
        assert first["file"]==last["file"] and first["start"]<last["start"]
        found = by_regime.setdefault(first["re"], [])
        if len(found)<2:
            found.append((first, last))

    def gradients(trace, truth):
        h = truth[:, :, :20].contiguous()
        ctx = model.prepare(h)
        errors = []
        for t in (0,20):
            h, _ = trace.issue(model, ctx, h, t)
            errors.append((h-truth[:, :, t+20:t+40])/ctx[1])
        errors = torch.stack(errors)
        center = errors.mean(3, keepdim=True)
        losses = (center.square().mean(), (errors-center).square().mean())
        torch.testing.assert_close(sum(losses), errors.square().mean(), atol=1.e-5, rtol=1.e-6)
        gradients = []
        for i, loss in enumerate(losses):
            values = torch.autograd.grad(loss, parameters, retain_graph=i==0)
            gradients.append(torch.cat([g.flatten() for g in values]))
        return (sum(gradients), *gradients)

    result = []
    with Trajectory(native) as trace:
        for condition, pairs in sorted(by_regime.items()):
            for first, last in pairs:
                truth = source.load([first], 40)
                baseline = gradients(trace, truth)
                comparisons = (("reflected", gradients(trace, reflect(truth))),
                               ("other_origin", gradients(trace, source.load([last], 40))))
                for other, gradient in comparisons:
                    for label, g, h in zip(("total", "mean", "within"), baseline, gradient):
                        norm = g.norm().item()
                        op = h.norm().item()
                        assert min(norm, op)>0.
                        result.append(dict(seed=seed, condition=condition, file=first["file"], origin=first["start"],
                                           other_origin=last["start"] if other=="other_origin" else first["start"],
                                           contrast=other, component=label, cosine=torch.dot(g,h).item()/(norm*op),
                                           gradient_norm=norm, comparison_norm=op, weight_sha256=digest))
        pairs = sum(len(v) for v in by_regime.values())
        assert trace.calls==pairs*3*2*4
    out = pd.DataFrame(result)
    out.assign(sample_denoiser_calls=trace.calls).to_csv(R/f"{TAG}_{seed}_source_alignment.csv", index=False)
    print(out.groupby(["contrast", "component", "condition"]).cosine.mean().groupby(level=[0,1]).mean()
          .round(5).to_string(), flush=True)


@torch.inference_mode()
def runtime(native, dev, seed, arms):
    start_case = dev.cases(200, "dev")[0]
    prefix = dev.load([start_case], 0).contiguous()
    models = {arm: final(native, seed, arm) for arm in arms}
    result = []

    def execute(model):
        h = prefix
        ctx = model.prepare(prefix)
        for t in range(0, 200, 20):
            h, _ = release(model, native, ctx, h, t)
        return h

    for arm, (model, _) in models.items():
        with Trajectory(native) as trace:
            h = prefix
            context = model.prepare(prefix)
            for t in range(0, 200, 20):
                h, _ = trace.issue(model, context, h, t)
            assert trace.calls==40 and h.isfinite().all()
        assert torch.equal(execute(model), h), arm
    torch.cuda.synchronize()
    for repeat in range(12):
        keys = list(arms)
        positions = keys[repeat%len(keys):]+keys[:repeat%len(keys)]
        for arm in positions:
            model, ledger = models[arm]
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter()
            execute(model)
            torch.cuda.synchronize()
            memory = torch.cuda.max_memory_allocated()-base
            result.append(dict(seed=seed, arm=arm, repeat=repeat, milliseconds=1.e3*(perf_counter()-start),
                               peak_bytes=memory, parameters=ledger["parameters"], weight_bytes=ledger.get("size"),
                               batch=1, horizon=200, sample_denoiser_calls=40))
    return pd.DataFrame(result)


def fixed_step(native, dev, seed, arms):
    tables = []
    for arm in arms:
        _, resume, _ = paths(seed, arm)
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model, parent, _ = load(native, state["config"]["arch"], seed)
        assert state["config"]["parent"]==parent
        model.load_state_dict(state["model"])
        digest = sha(resume)
        for reflected in (False, True):
            rows = score(native, dev, model, seed, arm, reflected).assign(step=state["step"], weight_sha256=digest)
            tables.append(rows)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(R/f"{TAG}_{seed}_fixed_parts.csv.gz", index=False)
    contrasts = [(arm, arm.rsplit("_", 1)[0]+"_plain") for arm in arms if arm.endswith("_reflected")]
    contrasts.extend((f"ordered_{policy}", f"{base}_{policy}") for policy in ("plain", "reflected")
                    for base in ("matched_simple", "independent"))
    checks = []
    for (role, lo, hi), rows in table.groupby(["role", "lo", "hi"]):
        for metric in ("mse", "within", "lag1", "lag4"):
            base = rows.groupby(["condition", "file", "arm"])[metric].mean().unstack()
            for arm, control in contrasts:
                if {arm, control}<=set(base.columns):
                    paired = gain_difference((-base).assign(field_energy=base[control]), arm, control)
                    checks.append(dict(seed=seed, role=role, lo=lo, hi=hi, metric=metric, arm=arm, control=control, **paired))
    summary = pd.DataFrame(checks)
    summary.to_csv(R/f"{TAG}_{seed}_fixed_paired.csv", index=False)
    print(summary.query('lo==21 and hi==200 and metric=="mse"').round(6).to_string(index=False), flush=True)


def run(seed):
    native = Native()
    dev = Episodes("dipred", "dev")
    source = Episodes("dipred", "fit")
    gradients = gradient_audit(native, source, seed)
    (R/f"{TAG}_{seed}_gradient.json").write_text(json.dumps(gradients, indent=2)+"\n")
    gradient_alignment(native, source, seed)
    runtime(native, dev, seed, (*ARMS, "no_corrector", "formal")).to_csv(R/f"{TAG}_{seed}_runtime.csv", index=False)
    fixed_step(native, dev, seed, ARMS)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args().seed)
