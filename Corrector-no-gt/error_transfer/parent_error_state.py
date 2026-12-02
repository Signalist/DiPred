"""Test delayed, supervised recovery of a signed parent error on matched autonomous histories."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, sha
from .data import ROOT
from .full_residual_train import atomic_save
from .parent_error_trajectory import paths as trajectory_paths
from .residual_change_data import segments

TAG = "parent_error_state"
ARMS = ("joint", "parent", "direct")
SEEDS = (42, 7)
R = ROOT / "results"
STEPS = 320
BATCH = 6


def conv_readout(inputs, width):
    net = nn.Sequential(
        nn.Conv3d(inputs, width, (3, 5, 5), padding=(1, 2, 2)), nn.SiLU(),
        nn.Conv3d(width, width, 3, padding=(1, 2, 2), dilation=(1, 2, 2)), nn.SiLU(),
        nn.Conv3d(width, 2, 1),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class ParentError(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.estimate = conv_readout(8, width)
        self.correct = conv_readout(10, width)

    def forward(self, x, action="normal"):
        parent_now = x
        if self.arm == "parent":
            raw, previous_correction, *_ = x.chunk(4, dim=1)
            parent_now = torch.cat((raw, previous_correction, raw, torch.zeros_like(raw)), dim=1)
        state = self.estimate(parent_now.contiguous(memory_format=torch.channels_last_3d))
        if action == "clear":
            state = torch.zeros_like(state)
        elif action == "flip":
            state = -state
        correction_features = torch.cat((x, state), dim=1)
        return self.correct(correction_features.contiguous(memory_format=torch.channels_last_3d)), state


def paths(arm, seed, width):
    name = f"{TAG}_{arm}_{seed}_w{width}"
    return ROOT / "weights" / f"{name}.pt", ROOT / "weights" / f"{name}_resume.pt", R / f"{name}_curve.csv"


class Trajectories:
    def __init__(self, seed, role, std):
        path, metadata = trajectory_paths(seed, role)
        manifest = json.loads(metadata.read_text())
        assert manifest["sha256"] == sha(path)
        data = torch.load(path, map_location="cpu")
        assert data["config"] == manifest["config"]
        self.config = data["config"]
        self.digest = manifest["sha256"]
        self.raw, self.applied, self.error = [data[key].cuda() for key in ("raw", "correction", "error")]
        self.cases = self.config["rows"]
        self.scale = self.config["scale"]
        self.input_units = self.scale / std

    def batch(self, ids, window):
        previous = self.raw[ids, window-1].float()
        previous_correction = self.applied[ids, window-1].float()
        reaching = previous + previous_correction * self.input_units
        raw = self.raw[ids, window].float()
        native_displacement = raw - reaching
        x = torch.cat((previous, previous_correction, raw, native_displacement), dim=1)
        applied = self.applied[ids, window].float()
        parent = self.error[ids, window-1]
        current = self.error[ids, window]
        return x, applied+current, parent, previous_correction, applied, current


def schedule(data, seed):
    rng = np.random.default_rng(seed+4603)
    episodes = pd.DataFrame(data.cases, columns=["file", "origin", "condition"])
    weights = 1/(episodes.groupby("condition").file.transform("nunique") *
                 episodes.groupby("file").file.transform("size"))
    weights = weights.to_numpy()
    return [(rng.choice(len(weights), BATCH, p=weights/weights.sum()), rng.integers(1, 10, BATCH))
            for _ in range(STEPS)]


def mean_sq(value):
    return value.square().mean((1, 2, 3, 4))


def oscillation(value):
    return value-value.mean(2, keepdim=True)


@torch.inference_mode()
def evaluate(net, data, action="normal"):
    rows = []
    for j in range(1, 10):
        for ids in torch.arange(len(data.cases), device="cuda").split(BATCH):
            x, target, parent, old_applied, applied, remaining = data.batch(ids, j)
            value, estimate = net(x, action)
            error = target-value
            # Signed error changes use the two independently generated native forecasts.
            target_change = segments(target-(parent+old_applied))
            estimated_change = segments(value-(estimate+old_applied))
            baseline_change = segments(applied-old_applied)
            actual_boundary = target[:, :, :5].mean(2, keepdim=True) - (
                parent[:, :, -5:]+old_applied[:, :, -5:]).mean(2, keepdim=True)
            estimated_boundary = value[:, :, :5].mean(2, keepdim=True) - (
                estimate[:, :, -5:]+old_applied[:, :, -5:]).mean(2, keepdim=True)
            baseline_boundary = applied[:, :, :5].mean(2, keepdim=True) - old_applied[:, :, -5:].mean(2, keepdim=True)
            values = (mean_sq(error), mean_sq(remaining), mean_sq(oscillation(error)), mean_sq(oscillation(remaining)),
                      mean_sq(estimate-parent), mean_sq(parent), mean_sq(oscillation(estimate-parent)),
                      mean_sq(oscillation(parent)), mean_sq(estimated_change-target_change),
                      mean_sq(baseline_change-target_change), mean_sq(estimated_boundary-actual_boundary),
                      mean_sq(baseline_boundary-actual_boundary))
            labels = ("mse", "base", "within", "base_within", "state_mse", "state_base",
                      "state_within", "state_base_within", "change_mse", "change_base", "boundary_mse", "boundary_base")
            for i, metrics in zip(ids.tolist(), torch.stack(values, dim=1).cpu().tolist()):
                file, origin, re = data.cases[i]
                rows.append(dict(file=file, origin=origin, condition=re, t=20*j, **dict(zip(labels, metrics))))
    return pd.DataFrame(rows)


def metrics(frame):
    fields = ["mse", "base", "within", "base_within", "state_mse", "state_base",
              "state_within", "state_base_within", "change_mse", "change_base", "boundary_mse", "boundary_base"]
    v = frame.groupby(["condition", "file"])[fields].mean().groupby(level=0).mean().mean()
    return dict(mse=v.mse, gain=100*(1-v.mse/v.base), within=100*(v.base_within-v.within)/v.base,
                state=100*(1-v.state_mse/v.state_base), state_wave=100*(1-v.state_within/v.state_base_within),
                change_gain=100*(1-v.change_mse/v.change_base), boundary_gain=100*(1-v.boundary_mse/v.boundary_base))


def build(width, arm, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return ParentError(width, arm).to(device="cuda", memory_format=torch.channels_last_3d)


def train(arm, seed, width, fit, dev):
    bestfile, last, curvefile = paths(arm, seed, width)
    net = build(width, arm, seed)
    plan = schedule(fit, seed)
    signature = sha(Path(__file__))
    config = dict(arm=arm, seed=seed, width=width, source_sha=signature, steps=STEPS,
                  batch=BATCH, params=sum(p.numel() for p in net.parameters()),
                  fit=fit.digest, dev=dev.digest, state_loss=.5 if arm!="direct" else 0.)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1.e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=5.e-5)
    start_step, best, elapsed, curve = 0, np.inf, 0., []
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu")
        assert checkpoint["config"] == config
        net.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        sch.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        start_step, best, elapsed, curve = [checkpoint[name] for name in ("step", "best", "seconds", "curve")]
    since = perf_counter()
    train_log = []
    for step, (ids, window) in enumerate(plan[start_step:], start_step+1):
        x, target, parent, *_ = fit.batch(torch.as_tensor(ids, device="cuda"), torch.as_tensor(window, device="cuda"))
        opt.zero_grad(set_to_none=True)
        forecast, state = net(x)
        loss = (forecast-target).square().mean()
        state_loss = (state-parent).square().mean()
        (loss+config["state_loss"]*state_loss).backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        sch.step()
        train_log.append((float(loss.detach()), float(state_loss.detach()), float(grad)))
        if step % 80 == 0:
            elapsed += perf_counter()-since
            dev_result = metrics(evaluate(net, dev))
            field_loss, parent_loss, grad = np.mean(train_log, axis=0)
            curve.append(dict(step=step, seconds=elapsed, train_field=field_loss,
                              train_state=parent_loss, grad=grad, **dev_result))
            if dev_result["mse"] < best:
                best = dev_result["mse"]
                atomic_save(dict(config=config, step=step, model=net.state_dict(), dev=dev_result), bestfile)
            atomic_save(dict(config=config, step=step, best=best, seconds=elapsed, curve=curve, model=net.state_dict(),
                             optimizer=opt.state_dict(), scheduler=sch.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()), last)
            pd.DataFrame(curve).to_csv(curvefile, index=False)
            print(seed, width, arm, step, dev_result, flush=True)
            train_log.clear()
            since = perf_counter()


def score(arm, seed, width, data, role, actions):
    saved, last, _ = paths(arm, seed, width)
    assert torch.load(last, map_location="cpu")["step"] == STEPS
    selected = torch.load(saved, map_location="cpu")
    assert selected["config"][role] == data.digest
    net = build(width, arm, seed)
    net.load_state_dict(selected["model"])
    for action in actions:
        tab = evaluate(net.eval(), data, action).assign(weight_sha256=sha(saved), seed=seed, width=width, arm=arm,
                                                      role=role, action=action)
        prefix = f"{TAG}_{arm}_{seed}_w{width}_{role}_{action}"
        tab.to_csv(R / f"{prefix}.csv.gz", index=False)
        print(prefix, metrics(tab), flush=True)


if __name__ == "__main__":
    from reliability.backbone import configure
    configure()
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("train", "score"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--widths", type=int, nargs="+", default=(12, 24))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--roles", nargs="+", choices=("fit", "dev"), default=("fit", "dev"))
    args = parser.parse_args()
    native_std = torch.load(CHECKPOINT, map_location="cpu")["normalization"]["std"].cuda()
    for seed in args.seeds:
        fit, dev = (Trajectories(seed, role, native_std) for role in ("fit", "dev"))
        for width in args.widths:
            for arm in args.arms:
                if args.task == "train":
                    train(arm, seed, width, fit, dev)
                else:
                    for role, data in (("fit", fit), ("dev", dev)):
                        if role in args.roles:
                            actions = ("normal", "clear", "flip") if role=="dev" and arm=="joint" else ("normal",)
                            score(arm, seed, width, data, role, actions)
