"""Screen whether denoising a published parent increment recovers useful signed error."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from flow import CHECKPOINT, Native, sha
from .data import CACHE, ROOT, Episodes, groups
from .full_residual_train import atomic_save
from .matched_full_score import load
from .simple_res_dynamics import SCALE

TAG = "parent_innovation_denoising"
SEEDS = (42, 7)
ARMS = ("denoising", "supervised", "implicit", "measured")
STEPS = 360
BATCH = 24
BLOCK = 4
WINDOWS = 10


def coarse(z):
    return F.avg_pool3d(z / SCALE, (5, BLOCK, BLOCK))


def jump(z):
    return z[:, :, 3] - z[:, :, 2]


def bundle_name(seed, role):
    return CACHE / f"{TAG}_{seed}_{role}.pt"


@torch.inference_mode()
def collect(native, seed, role):
    ds = Episodes("dipred", role)
    model, digest, _ = load(native, "independent", seed)
    cases = ds.cases(20 * WINDOWS, role, seed)
    columns = ("parent", "initial", "native", "repair", "target", "target_state", "field_energy", "wave_energy")
    values = {label: [] for label in columns}
    rows = []
    trace = []

    def observe(_, args):
        if not trace:
            assert args[0].count_nonzero() == 0
        trace.append(int(args[1][0]))

    hook = native.net.net.register_forward_pre_hook(observe)
    try:
        for batch in groups(cases, 4):
            truth = ds.load(batch, 20 * WINDOWS)
            h = truth[:, :, :20].contiguous()
            init = coarse(h)
            ctx = model.prepare(h)
            for i in range(WINDOWS):
                t = 20 * i
                trace.clear()
                raw, a, b = model.issue(native, ctx, h, t)
                assert trace == [99, 66, 33, 0]
                repair = a + b
                released = (raw + repair).contiguous()
                if i:
                    target = truth[:, :, t+20:t+40] - released
                    parent = coarse(h)
                    target_state = jump(coarse(truth[:, :, t:t+20])) - jump(parent)
                    wave = target - target.mean(2, keepdim=True)
                    data = (parent, init, coarse(raw), coarse(repair), coarse(target), target_state,
                            target.square().mean((1, 2, 3, 4)), wave.square().mean((1, 2, 3, 4)))
                    for label, value in zip(columns, data):
                        values[label].append(value.cpu())
                    rows.extend((row["file"], row["re"], row["start"], t) for row in batch)
                h = released
    finally:
        hook.remove()

    config = dict(seed=seed, role=role, parent=digest, backbone=sha(CHECKPOINT), code=sha(Path(__file__)),
                  calls=len(cases)*WINDOWS*4, cases=len(cases), schedule=[99, 66, 33, 0])
    atomic_save(dict(config=config, rows=rows, **{k: torch.cat(v) for k, v in values.items()}),
                bundle_name(seed, role))
    print("collected", config, flush=True)


class Data:
    def __init__(self, seed, role):
        path = bundle_name(seed, role)
        d = torch.load(path, map_location="cpu")
        self.config = d.pop("config")
        assert self.config["role"] == role and self.config["seed"] == seed
        self.digest = sha(path)
        self.rows = pd.DataFrame(d.pop("rows"), columns=["file", "condition", "origin", "t"])
        self.values = {k: v.cuda() for k, v in d.items()}
        assert len(self.rows) == self.config["cases"] * (WINDOWS-1)
        self.mass = 1/(self.rows.groupby("condition").file.transform("nunique") *
                       self.rows.groupby("file").file.transform("size"))

    def batch(self, indices):
        return {k: v[indices] for k, v in self.values.items()}


def features(d):
    parent = d["parent"]
    old = parent[:, :, 1] - parent[:, :, 0]
    recent_mean = parent[:, :, 2:].mean(2)
    condition = torch.cat((recent_mean, old, recent_mean-parent[:, :, 1],
                           jump(d["initial"])), dim=1)
    current = torch.cat((d["native"].flatten(1, 2), d["repair"].flatten(1, 2), condition), dim=1)
    return condition, current, jump(parent)


def net(inputs, outputs, width):
    model = nn.Sequential(nn.Conv2d(inputs, width, 3, padding=1), nn.SiLU(),
                          nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.SiLU(),
                          nn.Conv2d(width, outputs, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = net(10, 2, 24)
        self.future = net(26, 8, 24)

    def restore(self, condition, observed):
        return self.state(torch.cat((condition, observed), dim=1))

    def predict(self, current, state):
        return self.future(torch.cat((current, state), dim=1)).unflatten(1, (2, 4))


def metrics(table):
    fields = ["field_energy", "field_gain", "wave_energy", "wave_gain", "state_energy", "state_gain"]
    values = table.groupby(["condition", "file"])[fields].mean().groupby(level=0).mean()
    return values


@torch.inference_mode()
def evaluate(model, data, arm, action):
    values = []
    for indices in torch.arange(len(data.rows), device="cuda").split(96):
        d = data.batch(indices)
        condition, current, observed = features(d)
        target = d["target_state"]
        state = target if arm == "measured" else model.restore(condition, observed)
        selected = {"normal": state, "zero": torch.zeros_like(state), "flip": -state}[action]
        p = model.predict(current, selected)
        delta = d["target"]
        factor = SCALE**2
        avg_field = (2*p*delta-p.square()).mean((1, 2, 3, 4))*factor
        sub = p-p.mean(2, keepdim=True)
        avg_wave = (2*sub*delta-sub.square()).mean((1, 2, 3, 4))*factor
        state_gain = (2*state*target-state.square()).mean((1, 2, 3))*factor
        state_energy = target.square().mean((1, 2, 3))*factor
        values.append(torch.stack((d["field_energy"], avg_field, d["wave_energy"],
                                  avg_wave, state_energy, state_gain), dim=1).cpu().numpy())
    stat = pd.DataFrame(np.concatenate(values), columns=["field_energy", "field_gain", "wave_energy",
                         "wave_gain", "state_energy", "state_gain"])
    return pd.concat((data.rows, stat), axis=1).assign(action=action)


def gains(x):
    return dict(field_gain_pct=100*x.field_gain/x.field_energy,
                wave_gain_pct=100*x.wave_gain/x.wave_energy,
                state_gain_pct=100*x.state_gain/x.state_energy)


def checkpoint(seed, arm):
    return ROOT / "weights" / f"{TAG}_{seed}_{arm}.pt"


def fit(source, dev, seed, arm):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+19061)
    noise_rng = torch.Generator(device="cuda").manual_seed(seed+808)
    model = Readout().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00005)
    state_scale = source.values["target_state"].square().mean((0, 2, 3), keepdim=True).sqrt()
    assert state_scale.min()>0
    prob = (source.mass / source.mass.sum()).to_numpy()
    config = dict(seed=seed, arm=arm, steps=STEPS, batch=BATCH, model=sum(p.numel() for p in model.parameters()),
                  source=source.digest, dev=dev.digest, code=sha(Path(__file__)))
    trace = []
    for step in range(1, STEPS+1):
        d = source.batch(torch.as_tensor(rng.choice(len(prob), BATCH, p=prob), device="cuda"))
        condition, current, observed = features(d)
        truth = d["target_state"]
        state = truth if arm == "measured" else model.restore(condition, observed)
        future = model.predict(current, state)
        field_loss = (future-d["target"]).square().mean()
        if arm == "denoising":
            # The base condition is fixed. The two synthetic candidates have identical clean increments.
            # Smooth Gaussian perturbations preserve the scale of errors seen on source histories.
            noise = torch.randn(truth.shape, generator=noise_rng, device=truth.device)
            noise = F.avg_pool2d(F.pad(noise, (1, 1, 1, 1), mode="reflect"), 3, stride=1)*3*state_scale
            clean = observed+truth
            inp = torch.cat((clean+noise, clean-noise))
            label = torch.cat((-noise, noise))
        else:
            inp = torch.cat((observed, observed))
            label = torch.cat((truth, truth))
        estimated = model.restore(condition.repeat(2, 1, 1, 1), inp)
        state_loss = (estimated-label).square().mean()
        weight = .25 if arm in ("denoising", "supervised") else 0.
        optimizer.zero_grad(set_to_none=True)
        (field_loss+weight*state_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        decay.step()
        trace.append((field_loss.item(), state_loss.item()))
        if step % 120 == 0:
            dev_metrics = gains(metrics(evaluate(model, dev, arm, "normal")).mean())
            print(seed, arm, step, np.mean(trace, axis=0), dev_metrics, flush=True)
            trace.clear()

    path = checkpoint(seed, arm)
    atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=decay.state_dict(),
                     rng=rng.bit_generator.state, noise_rng=noise_rng.get_state(), config=config, step=STEPS), path)
    return model, sha(path)


def summarize(rows):
    result = []
    for (seed, arm, role, action), table in rows.groupby(["seed", "arm", "role", "action"]):
        for lo, hi in ((21, 40), (21, 200), (161, 200)):
            re = metrics(table[(table.t>=lo-1)&(table.t<hi)])
            for condition, stat in [("equal_Re", re.mean()), *re.iterrows()]:
                result.append(dict(seed=seed, arm=arm, role=role, action=action, lo=lo, hi=hi,
                                   condition=condition, **gains(stat)))
    out = pd.DataFrame(result)
    out.to_csv(ROOT/"results"/f"{TAG}_summary.csv", index=False)
    print(out.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200').round(4).to_string(index=False),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("collect", "fit"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.task == "collect":
        native = Native()
        for seed in args.seeds:
            for role in ("fit", "dev"):
                collect(native, seed, role)
    else:
        torch.set_float32_matmul_precision("high")
        rows = []
        manifest = []
        for seed in args.seeds:
            source, dev = [Data(seed, role) for role in ("fit", "dev")]
            assert not set(source.rows.file) & set(dev.rows.file)
            assert source.config["parent"] == dev.config["parent"]
            manifest.extend(dict(**d.config, sha256=d.digest) for d in (source, dev))
            for arm in ARMS:
                model, digest = fit(source, dev, seed, arm)
                for data in (source, dev):
                    for action in ("normal", "zero", "flip"):
                        result = evaluate(model, data, arm, action)
                        rows.append(result.assign(seed=seed, arm=arm, role=data.config["role"], weight_sha256=digest))
        values = pd.concat(rows, ignore_index=True)
        values.to_csv(ROOT/"results"/f"{TAG}_scores.csv.gz", index=False)
        (ROOT/"results"/f"{TAG}_data.json").write_text(json.dumps(manifest, indent=2)+"\n")
        summarize(values)
