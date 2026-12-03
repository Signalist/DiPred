"""Compare learned signed phase actions by their finite, measured downstream response."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .phase_child_direction import AXES, coefficient_rms, masks, normalize
from .phase_child_observer import PhaseReadout, confidence, keys
from .phase_residual_supervision import FRAMES, MAX_COEFFICIENT, R, decomposition, expand, model_for, tile_average
from .transport_split_score import PULSES

TAG = "phase_candidate_ranking"
READERS = ("current", "early_child", "late_child")
ACTIONS = ("zero", *(f"{arm}_{sign}" for arm in READERS for sign in ("plus", "minus")))
METRICS = ("current_fit", "current_held", "next_fit", "next_held", "current_full", "next_full")
DOSE = .025
STEPS = 400
MINIBATCH = 12


def inputs(ctx, history, raw, base, phase):
    center, unit = ctx[0][:2]
    features = torch.cat(((raw-center)/unit, base, (history-center)/unit, phase, ctx[1]), 1)
    return F.avg_pool3d(features, (1, 2, 2))


def publish(raw, a, b, numeric, basis, coefficient, unit):
    return (raw+a+(b+(numeric+expand(coefficient)*basis)*unit)).contiguous()


@torch.no_grad()
def labels(native, model, dataset, selected):
    data = {key: [] for key in ("x", "energy", *READERS)}
    with Trajectory(native) as trace:
        for batch in groups(selected, BATCH):
            truth = dataset.load(batch, 200)
            prefix = truth[:, :, :FRAMES].contiguous()
            ctx = model.prepare(prefix)
            center, unit = ctx[0][:2]
            history = prefix
            for t in range(0, max(PULSES)+FRAMES, FRAMES):
                if t not in PULSES:
                    history, _ = trace.issue(model, ctx, history, t)
                    continue
                trace.stages.clear()
                raw, a, b = model.core.issue(native, ctx[0], history, t)
                assert trace.stages == [99, 66, 33, 0]
                base, numeric, coeff, basis = model.parts(ctx, history, raw, a, b)
                observed = truth[:, :, t+FRAMES:t+2*FRAMES]
                future = truth[:, :, t+2*FRAMES:t+3*FRAMES]
                energy = tile_average(basis.square())
                current, _, _ = decomposition((observed-center)/unit-base-numeric, basis)
                data["x"].append(inputs(ctx, history, raw, base, basis).cpu())
                data["energy"].append(energy.cpu())
                data["current"].append(current.cpu())
                fit, _ = masks(future)
                with torch.enable_grad():
                    z = torch.zeros_like(coeff, requires_grad=True)
                    released = publish(raw, a, b, numeric, basis, z, unit)
                    child, _ = trace.issue(model, ctx, released, t+FRAMES)
                    residual = ((child-future)/unit).square()
                    for j, arm in enumerate(READERS[1:]):
                        time = torch.arange(FRAMES, device=fit.device)[:, None, None]
                        section = fit & ((time < FRAMES//2) if j == 0 else (time >= FRAMES//2))
                        gradient, = torch.autograd.grad(residual[:, :, section].sum(), z, retain_graph=j == 0)
                        label = normalize(gradient, energy, coefficient_rms(current, energy))
                        assert label.isfinite().all()
                        data[arm].append(label.cpu())
                history = publish(raw, a, b, numeric, basis, coeff, unit)
        assert trace.calls == 4*len(selected)*(max(PULSES)//FRAMES+1+len(PULSES))
    return {k: torch.cat(v) for k, v in data.items()}, trace.calls


class Ranking(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv3d(10, 12, 3, stride=(2, 2, 2), padding=1), nn.SiLU())
        self.score = nn.Sequential(nn.Conv3d(14, 16, 3, padding=1), nn.SiLU(),
                                   nn.AdaptiveAvgPool3d((2, 2, 4)), nn.Flatten(), nn.Linear(256, 1))

    def forward(self, fields, delta):
        state = self.encode(fields)
        paired = state[:, None].expand(-1, len(ACTIONS), -1, -1, -1, -1)
        perturbation = F.avg_pool3d(delta.flatten(0, 1), 2)
        score = self.score(torch.cat((paired.flatten(0, 1), perturbation), 1))
        return score.reshape(len(fields), len(ACTIONS))


def train(seed, name, model, available, config, objective):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=1.e-5)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00009)
    rng = np.random.default_rng(seed+841)
    curve, recent = [], []
    for step in range(1, STEPS+1):
        batch = torch.as_tensor(rng.choice(available, MINIBATCH, replace=False))
        loss = objective(model, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        lr.step()
        recent.append(loss.detach())
        if step % 80 == 0:
            curve.append(dict(step=step, loss=torch.stack(recent).mean().item()))
            recent.clear()
    state = dict(config=config, arm=name, step=STEPS, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=lr.state_dict(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                 numpy_rng=rng.bit_generator.state)
    atomic_save(state, ROOT/"weights"/f"{TAG}_{seed}_{name}.pt")
    pd.DataFrame(curve).to_csv(R/f"{TAG}_{seed}_{name}_curve.csv", index=False)
    return model.eval()


def candidates(readers, features, basis):
    energy = tile_average(basis.square())
    fields = [reader(features) for reader in readers.values()]
    limit = [coefficient_rms(MAX_COEFFICIENT*field.sign(), energy) for field in fields]
    target = torch.stack(limit).amin(0).clamp_max(DOSE)
    result = [torch.zeros_like(fields[0])]
    for field in fields:
        scaled = normalize(-field*energy, energy, target)
        result.extend((scaled, -scaled))
    return result, target


@torch.inference_mode()
def trial(native, model, readers, dataset, selected):
    data = {key: [] for key in ("x", "delta", "loss", "dose")}
    rows = []
    with Trajectory(native) as trace:
        for batch in groups(selected, BATCH):
            truth = dataset.load(batch, 200)
            prefix = truth[:, :, :FRAMES].contiguous()
            history = prefix
            ctx = model.prepare(prefix)
            many = model.prepare(prefix.repeat(len(ACTIONS), 1, 1, 1, 1))
            unit = ctx[0][1]
            for t in range(0, max(PULSES)+FRAMES, FRAMES):
                if t not in PULSES:
                    history, _ = trace.issue(model, ctx, history, t)
                    continue
                trace.stages.clear()
                raw, a, b = model.core.issue(native, ctx[0], history, t)
                assert trace.stages == [99, 66, 33, 0]
                base, numeric, coeff, basis = model.parts(ctx, history, raw, a, b)
                features = inputs(ctx, history, raw, base, basis)
                zs, target_dose = candidates(readers, features, basis)
                delta = torch.stack([expand(z)*basis for z in zs], dim=1)
                dose = delta.square().mean((2, 3, 4, 5)).sqrt()
                torch.testing.assert_close(dose[:, 1:], target_dose[:, None].expand(-1, len(ACTIONS)-1),
                                           atol=3.e-6, rtol=3.e-4)
                here = [publish(raw, a, b, numeric, basis, z, unit) for z in zs]
                child, _ = trace.issue(model, many, torch.cat(here), t+FRAMES)
                current = (torch.stack(here, 1)-truth[:, None, :, t+FRAMES:t+2*FRAMES]).square()
                future_truth = truth[:, :, t+2*FRAMES:t+3*FRAMES]
                future = (child.unflatten(0, (len(ACTIONS), len(batch))).transpose(0, 1)-future_truth[:, None]).square()
                fit, held = masks(future_truth)
                loss = torch.stack((current[:, :, :, fit].mean((2, 3)), current[:, :, :, held].mean((2, 3)),
                                    future[:, :, :, fit].mean((2, 3)), future[:, :, :, held].mean((2, 3)),
                                    current.mean((2, 3, 4, 5)), future.mean((2, 3, 4, 5))), dim=2)
                for key, value in (("x", features), ("delta", F.avg_pool3d(delta.flatten(0, 1), (1, 2, 2))
                                      .unflatten(0, (len(batch), len(ACTIONS)))), ("loss", loss), ("dose", dose)):
                    data[key].append(value.cpu())
                rows.extend(dict(file=r["file"], condition=r["re"], origin=r["start"], t=t) for r in batch)
                history = publish(raw, a, b, numeric, basis, coeff, unit)
        assert trace.calls == 4*len(selected)*(max(PULSES)//FRAMES+1+len(PULSES)*len(ACTIONS))
    return pd.DataFrame(rows), {k: torch.cat(v) for k, v in data.items()}, trace.calls


def gain(loss):
    return (loss[:, :1]-loss)/loss[:, :1].clamp_min(1.e-12)


def evaluate(seed, rows, data, ranks, mean, split):
    loss = data["loss"]
    both = {"zero": torch.zeros(len(rows), dtype=torch.long), "static_next": mean.argmax().repeat(len(rows)),
            "oracle_current": loss[:, :, 0].argmin(1), "oracle_next": loss[:, :, 2].argmin(1)}
    for arm, model in ranks.items():
        with torch.inference_mode():
            both[arm] = torch.cat([model(x.cuda(), y.cuda()).argmax(1).cpu() for x, y in
                                   zip(data["x"].split(MINIBATCH), data["delta"].split(MINIBATCH))])
    scores = []
    for name, ids in both.items():
        stats = loss[torch.arange(len(rows)), ids].numpy()
        values = rows.assign(split=split, selection=name, action=np.asarray(ACTIONS)[ids.numpy()])
        scores.append(values.assign(**dict(zip(METRICS, stats.T))))
    result = pd.concat(scores, ignore_index=True)
    paired = []
    for scope, frame in (("all", result), *result.groupby("t")):
        for metric in ("current_held", "next_held", "current_full", "next_full"):
            v = frame.groupby(["condition", "file", "selection"])[metric].mean().unstack("selection")
            compares = [(name, "zero") for name in both if name != "zero"]
            compares.extend((("rank_next", "rank_current"), ("rank_next", "static_next"),
                             ("oracle_next", "oracle_current")))
            for name, control in compares:
                result_row = gain_difference((-v).assign(field_energy=v[control]), name, control)
                paired.append(dict(seed=seed, split=split, scope=scope, metric=metric, selection=name,
                                   control=control, **result_row))
    return result, pd.DataFrame(paired)


def run(seed):
    native = Native()
    source = Episodes("dipred", "fit")
    selected = keys(source, "fit", seed)
    regimes = sorted({r["re"] for r in selected})
    withheld = [regimes[i] for i in (1, 4, 7)]
    first, last = selected[::2], selected[1::2]
    assert all(a["file"] == b["file"] and a["start"] < b["start"] for a, b in zip(first, last))
    first = [r for r in first if r["re"] not in withheld]
    model, meta = model_for(native, seed, "ordered", last=True)
    config = dict(seed=seed, reference=meta["sha256"], native=sha(CHECKPOINT), code=sha(Path(__file__)),
                  held_re=withheld, pulses=PULSES, steps=STEPS, batch=MINIBATCH, dose=DOSE,
                  actions=ACTIONS, readers=READERS, reader_origins={r["file"]: r["start"] for r in first})
    data, label_calls = labels(native, model, source, first)
    print("source direction labels", label_calls, flush=True)
    readers = {}
    for arm in READERS:
        torch.manual_seed(seed)

        def objective(reader, batch):
            p = reader(data["x"][batch].cuda())
            return ((p-data[arm][batch].cuda()).square()*confidence(data["energy"][batch].cuda())).mean()

        readers[arm] = train(seed, arm, PhaseReadout().cuda(), np.arange(len(data["x"])), config, objective)
    del data
    source_rows, source_data, source_calls = trial(native, model, readers, source, last)
    print("source actual responses", source_calls, flush=True)
    available = np.flatnonzero(~source_rows.condition.isin(withheld))
    held = np.flatnonzero(source_rows.condition.isin(withheld))
    cfg = dict(**config, rank_origins={r["file"]: r["start"] for r in last if r["re"] not in withheld})
    ranks = {}
    for arm, column in (("rank_current", 0), ("rank_next", 2)):
        torch.manual_seed(seed)
        target = (gain(source_data["loss"][:, :, column])/.012).softmax(1)

        def objective(rank, batch):
            logit = rank(source_data["x"][batch].cuda(), source_data["delta"][batch].cuda())
            return F.cross_entropy(logit, target[batch].cuda())

        ranks[arm] = train(seed, arm, Ranking().cuda(), available, cfg, objective)
    mean = gain(source_data["loss"][available, :, 2]).mean(0)
    dev = Episodes("dipred", "dev")
    dev_rows, dev_data, dev_calls = trial(native, model, readers, dev, keys(dev, "dev", seed))
    subsets = [("fit", source_rows.iloc[available], {k: v[available] for k, v in source_data.items()}),
               ("held_re", source_rows.iloc[held], {k: v[held] for k, v in source_data.items()}),
               ("dev", dev_rows, dev_data)]
    result, paired = [], []
    actions = []
    for split, rows, batch in subsets:
        table, report = evaluate(seed, rows, batch, ranks, mean, split)
        result.append(table)
        paired.append(report)
        for j, action in enumerate(ACTIONS):
            records = rows.assign(split=split, action=action, dose=batch["dose"][:, j].numpy())
            actions.append(records.assign(**dict(zip(METRICS, batch["loss"][:, j].numpy().T))))
    pd.concat(result).to_csv(R/f"{TAG}_{seed}_selections.csv.gz", index=False)
    pd.concat(actions).to_csv(R/f"{TAG}_{seed}_actions.csv.gz", index=False)
    report = pd.concat(paired)
    report.to_csv(R/f"{TAG}_{seed}_paired.csv", index=False)
    budget = dict(**cfg, label_calls=label_calls, source_action_calls=source_calls, dev_action_calls=dev_calls,
                  dev_cases=len(dev_rows)//len(PULSES))
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(budget, indent=2)+"\n")
    print(report[(report.scope=="all") & (report.metric=="next_held")].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args().seed)
