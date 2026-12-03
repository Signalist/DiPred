"""Train complete residual models on physical reflections at matched rollout budgets."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .contrast_evolution_score import components
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import PERIODS, load
from .matched_temporal_gradient import signature
from .parent_innovation_denoising_score import gain_difference
from .simple_res_correspondence_score import load as official
from .simple_res_dynamics import SCALE
from .six_window_feedback import LEADS, STEPS, training_plan
from .transverse_reflection import FRAMES, reflect

TAG = "reflected_residual_training"
R = ROOT/"results"
BATCH = 4
ARCHITECTURES = ("ordered", "independent", "matched_simple")
POLICIES = ("plain", "reflected")
ARMS = tuple(f"{arch}_{policy}" for arch in ARCHITECTURES for policy in POLICIES)


def paths(seed, arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt", ROOT/"weights"/f"{stem}_resume.pt", R/f"{stem}_curve.csv"


def masks(plan, seed):
    rng = np.random.default_rng(55487+seed)
    take = []
    for rows, _ in plan:
        assert len(rows)==BATCH
        selected = np.zeros(BATCH, dtype=bool)
        selected[rng.choice(BATCH, BATCH//2, replace=False)] = True
        take.append(selected)
    return np.stack(take)


def physical_examples(truth, flags):
    mask = torch.as_tensor(flags, device=truth.device)[:, None, None, None, None]
    return torch.where(mask, reflect(truth), truth)


def train(native, source, dev, seed, arm):
    architecture, policy = arm.rsplit("_", 1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = load(native, architecture, seed)
    plan = training_plan(source, seed)
    orientations = masks(plan, seed) if policy=="reflected" else np.zeros((STEPS, BATCH), dtype=bool)
    cfg = dict(seed=seed, arm=arm, parent=parent, arch=architecture, policy=policy, steps=STEPS,
               unroll=LEADS, schedule=signature(plan), mirror_schedule=hashlib.sha256(orientations.tobytes()).hexdigest(),
               reflections=int(orientations.sum()), parameters=sum(p.numel() for p in model.parameters()),
               backbone=sha(CHECKPOINT), code=sha(Path(__file__)), transform=sha(Path(__file__).with_name("transverse_reflection.py")))
    best, resume, history = paths(seed, arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=1.e-5)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00003)
    offset, calls, elapsed, seen, curve = 0, 0, 0., 0, []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        assert state["config"]==cfg
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rate.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        offset, calls, elapsed, seen, curve = (state[k] for k in ("step", "calls", "seconds", "seen", "curve"))
    cases = dev.cases(200, "dev")

    def assess(step, extra):
        model.eval()
        metrics = validation(model, native, dev, cases)
        model.train()
        if not curve or metrics["primary"]<min(r["primary"] for r in curve):
            atomic_save(dict(config=cfg, model=model.state_dict(), step=step, metric=metrics), best)
        curve.append(dict(step=step, calls=calls, seconds=elapsed, reflected=seen, **metrics, **extra))
        print(seed, arm, step, metrics, flush=True)

    if not curve:
        assess(0, {})
    tick = perf_counter()
    summary = []
    for step, (batch, burn) in enumerate(plan[offset:], offset+1):
        flags = orientations[step-1]
        truth = physical_examples(source.load(batch, FRAMES*(burn+LEADS)), flags)
        h = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, FRAMES*j)
        optimizer.zero_grad(set_to_none=True)
        errors = []
        for j in range(burn, burn+LEADS):
            h, _ = release(model, native, ctx, h, FRAMES*j)
            target = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            errors.append(((h-target)/ctx[1]).square().mean((1,2,3,4)))
        loss = torch.stack(errors).mean(0)
        loss.mean().backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        rate.step()
        counts = torch.as_tensor(flags, device=loss.device)
        split = ((~counts)*loss.detach()).sum().item(), (counts*loss.detach()).sum().item(), int(flags.sum())
        summary.append((loss.detach().mean().item(), gradient.item(), *split))
        calls += 4*len(batch)*(burn+LEADS)
        seen += int(flags.sum())
        if step%80==0:
            elapsed += perf_counter()-tick
            arr = np.asarray(summary)
            reflected = arr[:, 4].sum()
            record = dict(train_loss=arr[:, 0].mean(), train_gradient=arr[:, 1].mean(),
                          original_train_loss=arr[:, 2].sum()/(BATCH*len(arr)-reflected))
            if reflected:
                record["reflected_train_loss"] = arr[:, 3].sum()/reflected
            assess(step, record)
            state = dict(config=cfg, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=rate.state_dict(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                         step=step, calls=calls, seconds=elapsed, seen=seen, curve=curve)
            atomic_save(state, resume)
            pd.DataFrame(curve).to_csv(history, index=False)
            summary.clear()
            tick = perf_counter()


class Reference:
    def __init__(self, correction):
        self.correction = correction

    def prepare(self, prefix):
        return None

    def issue(self, native, ctx, history, t):
        raw = native(history)
        if self.correction is None:
            return raw, torch.zeros_like(raw), torch.zeros_like(raw)
        h, forecast = ((value-native.mean)/native.std for value in (history, raw))
        difference = self.correction(h, forecast)*SCALE
        return raw, difference, torch.zeros_like(raw)


def final(native, seed, arm):
    if arm=="no_corrector":
        return Reference(None), dict(arm=arm, seed=seed, parameters=0, weight_sha256=sha(CHECKPOINT))
    if arm=="formal":
        model, digest = official("long_pool_fixed", seed, native)
        return Reference(model), dict(arm=arm, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                                      weight_sha256=digest)
    path, resume, _ = paths(seed, arm)
    best = torch.load(path, map_location="cpu", weights_only=False)
    state = torch.load(resume, map_location="cpu", weights_only=False)
    assert state["step"]==STEPS and state["config"]==best["config"] and state["seen"]==state["config"]["reflections"]
    assert best["step"]==min(state["curve"], key=lambda r: r["primary"])["step"]
    model, parent, _ = load(native, state["config"]["arch"], seed)
    assert state["config"]["parent"]==parent
    model.load_state_dict(best["model"])
    ledger = dict(**state["config"], calls=state["calls"], seconds=state["seconds"], selected=best["step"],
                  sha256=sha(path), final_sha256=sha(resume), size=path.stat().st_size)
    return model.eval(), ledger


@torch.inference_mode()
def score(native, dev, model, seed, arm, reflected=False):
    horizon = 200 if reflected else 400
    cases = dev.cases(horizon, "dev")
    frames = []
    with Trajectory(native) as trace:
        for batch in groups(cases, BATCH):
            truth = dev.load(batch, horizon)
            if reflected:
                truth = reflect(truth)
            h = truth[:, :, :FRAMES].contiguous()
            ctx = model.prepare(h)
            errors = []
            for t in range(0, horizon, FRAMES):
                h, _ = trace.issue(model, ctx, h, t)
                errors.append(h-truth[:, :, t+FRAMES:t+2*FRAMES])
            for j, case in enumerate(batch):
                for lo, hi in PERIODS:
                    if hi>horizon:
                        continue
                    pieces = [e[j:j+1] for e in errors[(lo-1)//FRAMES:hi//FRAMES]]
                    stats = components(pieces)
                    together = torch.cat(pieces, dim=2).double()
                    stats.update(lag1=together.diff(dim=2).square().mean().item(),
                                 lag4=(together[:, :, 4:]-together[:, :, :-4]).square().mean().item())
                    frames.append(dict(seed=seed, arm=arm, role="reflected" if reflected else "native", file=case["file"],
                                       condition=case["re"], origin=case["start"], lo=lo, hi=hi, **stats))
        assert trace.calls==len(cases)*4*(horizon//FRAMES)
    return pd.DataFrame(frames)


def summarize(seed, tables, complete):
    comparisons = [(arch+"_reflected", arch+"_plain") for arch in ARCHITECTURES]
    comparisons.extend((f"ordered_{policy}", f"{arch}_{policy}") for policy in POLICIES
                       for arch in ("matched_simple", "independent"))
    comparisons.extend(("ordered_reflected", ref) for ref in ("no_corrector", "formal"))
    report = []
    for (role, lo, hi), rows in tables.groupby(["role", "lo", "hi"]):
        for metric in ("mse", "within", "lag1", "lag4"):
            v = rows.groupby(["condition", "file", "arm"])[metric].mean().unstack()
            for arm, control in comparisons:
                if {arm, control}<=set(v.columns):
                    paired = gain_difference((-v).assign(field_energy=v[control]), arm, control)
                    report.append(dict(seed=seed, role=role, lo=lo, hi=hi, metric=metric, arm=arm, control=control, **paired))
            if complete:
                ordered = v.ordered_plain-v.ordered_reflected
                for arch in ("independent", "matched_simple"):
                    effect = pd.DataFrame(dict(ordered=ordered, other=v[f"{arch}_plain"]-v[f"{arch}_reflected"],
                                               field_energy=v.matched_simple_plain))
                    paired = gain_difference(effect, "ordered", "other")
                    report.append(dict(seed=seed, role=role, lo=lo, hi=hi, metric=metric, arm="reflection_interaction",
                                       control=arch, **paired))
    table = pd.DataFrame(report)
    table.to_csv(R/f"{TAG}_{seed}_paired.csv", index=False)
    quality = tables.groupby(["role", "lo", "hi", "arm", "condition", "file"])[["mse", "within", "lag1", "lag4"]].mean()
    by_re = quality.groupby(level=[0,1,2,3,4]).mean()
    by_re.to_csv(R/f"{TAG}_{seed}_per_re.csv")
    print(table.query('lo==21 and hi==200 and metric=="mse"').round(5).to_string(index=False), flush=True)


def assess(native, dev, seed, arms):
    rows, budget = [], []
    for arm in (*arms, "no_corrector", "formal"):
        model, ledger = final(native, seed, arm)
        budget.append(ledger)
        for reflection in (False, True):
            if reflection and arm in ("no_corrector", "formal"):
                continue
            rows.append(score(native, dev, model, seed, arm, reflection))
    tables = pd.concat(rows, ignore_index=True)
    tables.to_csv(R/f"{TAG}_{seed}_parts.csv.gz", index=False)
    entries = [i for i in budget if "calls" in i]
    assert len({(i["calls"], i["steps"], i["schedule"]) for i in entries})==1
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(budget, indent=2)+"\n")
    summarize(seed, tables, set(arms)==set(ARMS))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42,))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--assess-only", action="store_true")
    args = parser.parse_args()
    native = Native()
    dev = Episodes("dipred", "dev")
    source = None if args.assess_only else Episodes("dipred", "fit")
    for seed in args.seeds:
        if source is not None:
            for arm in args.arms:
                train(native, source, dev, seed, arm)
        assess(native, dev, seed, args.arms)
