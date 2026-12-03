"""Fit a stable spatial update of predicted residual modes inside one 20-frame window."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .signed_field_recurrence import UNIT
from .single_window_lead_state import make_basis
from .single_window_residual import BATCH, CHECK_EVERY, FRAMES, STEPS, checkpoint, collect, measures, origins
from .single_window_residual import stratum_weights, summarize
from .single_window_ridge_state import DENSE_STARTS, OUTPUT, TAG as RIDGE, WIDTH, features, reconstruction
from .single_window_split_state import MEAN_WIDTH, TAG as SPLIT, path_for, split_features
from .train_signed_field import R, partitions

TAG = "single_window_patch_transport"
ARMS = ("spatial_transport", "point_transport", "frame_spatial")
PRIMARY = ARMS[0]
RESET = "transport_reset"
EDITED = "transport_current"
REFERENCES = ("split_ordered", "lead_ordered", "shared_ordered", "wide_simple", "simple", "no_corrector")
PAIRS = tuple((PRIMARY, other) for other in (*ARMS[1:], RESET, EDITED, *REFERENCES))
PAIRS += (("frame_spatial", "split_ordered"), ("point_transport", "frame_spatial"))
PATCHES = 128
MODES = 8
CAPACITY = (WIDTH+1)*OUTPUT + 4*5


class PatchTransport(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.level = nn.Linear(MEAN_WIDTH, OUTPUT)
        self.change = nn.Linear(WIDTH-MEAN_WIDTH, OUTPUT, bias=False)
        self.stencil = nn.Parameter(torch.zeros(4, 5))
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("standard", torch.ones(WIDTH))
        common, low, phase, permutation = make_basis("cpu")
        for name, value in (("common", common), ("low", low), ("phase", phase), ("permutation", permutation)):
            self.register_buffer(name, value, persistent=False)
        grid = torch.arange(PATCHES).reshape(8, 16)
        padded = F.pad(grid, (1, 1, 1, 1), value=PATCHES)
        neighbors = torch.stack((grid, padded[1:-1, :-2], padded[1:-1, 2:], padded[:-2, 1:-1], padded[2:, 1:-1]))
        self.register_buffer("neighbors", neighbors.flatten(1), persistent=False)

    @torch.no_grad()
    def initialize(self, state):
        self.center.copy_(state["center"])
        self.standard.copy_(state["standard"])
        self.level.weight.copy_(state["weight"][:MEAN_WIDTH].T)
        self.level.bias.copy_(state["bias"])
        self.change.weight.copy_(state["weight"][MEAN_WIDTH:].T)

    def design(self, native, history, raw):
        basis = self.common, self.low, self.phase, self.permutation
        return (split_features(features(native, history, raw, "ordered"), basis)-self.center)/self.standard

    def kernel(self):
        bound = 1. + self.stencil.abs().sum(dim=1, keepdim=True)
        return .85 * (self.stencil / bound).repeat(2, 1)

    def propagate(self, previous, kernel, point):
        if point:
            sources = torch.stack((previous, *(previous.roll(k, dims=1) for k in (-1, 1, -2, 2))), dim=2)
        else:
            sources = F.pad(previous, (0, 1))[..., self.neighbors]
        return (sources * kernel[None, :, :, None]).sum(dim=2)

    def evolve(self, innovation, mode, pulse=None):
        kernel = self.kernel()
        if mode == RESET:
            return innovation
        if mode == "frame_spatial":
            flat = innovation.flatten(0, 1)
            extra = self.propagate(flat, kernel, False).reshape_as(innovation)
            return innovation + extra
        state = innovation[:, 0]
        states = [state]
        for index, proposal in enumerate(innovation.unbind(dim=1)[1:], 1):
            state = proposal + self.propagate(state, kernel, mode == "point_transport")
            if pulse is not None and index == pulse[0]:
                state = state + pulse[1]
            states.append(state)
        return torch.stack(states, dim=1)

    def normalized_correction(self, design, mode=None):
        variation = self.change(design[..., MEAN_WIDTH:])
        innovation = (variation @ self.low).transpose(2, 3)
        solved = self.evolve(innovation, self.mode if mode is None else mode)
        adjustment = (solved-innovation).transpose(2, 3) @ self.low.T
        dynamic = variation + adjustment
        level = self.level(design[:, :1, :, :MEAN_WIDTH])
        return reconstruction(level + (dynamic-dynamic.mean(dim=1, keepdim=True)))

    def correction(self, native, history, raw, mode=None):
        return UNIT * self.normalized_correction(self.design(native, history, raw), mode)


def load_transport(arm, seed):
    data = torch.load(checkpoint(arm, seed, TAG), map_location="cpu")
    assert (data["arm"], data["seed"], data["backbone"]) == (arm, seed, sha(CHECKPOINT))
    model = PatchTransport(arm)
    model.load_state_dict(data["model"])
    return model.cuda().eval().requires_grad_(False)


@torch.no_grad()
def feature_cache(model, native, tensors):
    blocks = [model.design(native, history, raw) for history, raw, _ in tensors.cuda().split(BATCH, dim=1)]
    return torch.cat(blocks), ((tensors[2]-tensors[1])/UNIT).cuda()


@torch.no_grad()
def validation(model, arrays, weights):
    design, truth = arrays
    error = [(model.normalized_correction(x)-y).square().mean(dim=(1, 2, 3, 4))
             for x, y in zip(design.split(BATCH), truth.split(BATCH))]
    return float(torch.cat(error).cpu().numpy() @ weights)


def train(native, panels, seeds):
    source_path = path_for("split_ordered")
    initial = torch.load(source_path, map_location="cpu")
    record = json.loads((R / f"{SPLIT}_verification.json").read_text())
    assert record["weights"]["split_ordered"] == sha(source_path)
    model = PatchTransport(PRIMARY)
    model.initialize(initial)
    fit_rows, fit_fields = panels["fit"]
    held_rows, held_fields = panels["source_selection"]
    fit_design, fit_truth = feature_cache(model.cuda(), native, fit_fields)
    held = feature_cache(model, native, held_fields)
    fit_weights, held_weights = stratum_weights(fit_rows), stratum_weights(held_rows)
    for seed in seeds:
        batches = np.random.default_rng(seed).choice(len(fit_rows), (STEPS, BATCH), p=fit_weights)
        batches = torch.as_tensor(batches, device="cuda")
        for arm in ARMS:
            model = PatchTransport(arm)
            model.initialize(initial)
            model = model.cuda()
            assert sum(p.numel() for p in model.parameters()) == CAPACITY
            opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=1.e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00012)
            curve = []
            for step in range(STEPS+1):
                if step:
                    batch = batches[step-1]
                    opt.zero_grad(set_to_none=True)
                    error = model.normalized_correction(fit_design[batch])-fit_truth[batch]
                    error.square().mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    opt.step()
                    scheduler.step()
                if step % CHECK_EVERY == 0:
                    value = validation(model, held, held_weights)
                    if not curve or value < min(row["held_mse"] for row in curve):
                        atomic_save(dict(arm=arm, seed=seed, backbone=sha(CHECKPOINT), split=sha(source_path),
                                         steps=step, model=model.state_dict()), checkpoint(arm, seed, TAG))
                    curve.append(dict(step=step, held_mse=value, kernel_norm=float(model.kernel().detach().abs().sum(1).max())))
            pd.DataFrame(curve).to_csv(R / f"{TAG}_{arm}_{seed}_curve.csv", index=False)
            print(arm, seed, min(curve, key=lambda row: row["held_mse"]), flush=True)


@torch.inference_mode()
def pulse_audit(nets):
    response = []
    for arm in (PRIMARY, "point_transport"):
        model = nets[arm]
        innovation = torch.zeros(1, FRAMES, MODES, PATCHES, device="cuda")
        perturbation = torch.zeros_like(innovation[:, 0])
        cell = 4*16+8
        perturbation[..., cell] = 1.
        first = 5
        trajectory = model.evolve(innovation, arm, pulse=(first, perturbation))
        assert trajectory[:, :first].count_nonzero() == 0
        assert (trajectory[:, first] == perturbation).all()
        assert model.kernel().abs().sum(dim=1).max() < .85
        for t in range(first, first+5):
            fields = trajectory[:, t].square()
            neighbor = torch.cat((fields[..., :cell], fields[..., cell+1:]), dim=-1).sum().item()
            local = fields[..., cell].sum().item()
            if arm == "point_transport":
                assert neighbor == 0.
            response.append(dict(arm=arm, injection_frame=first+1, response_frame=t+1, local=local, other=neighbor))
    return response


@torch.inference_mode()
def score(native, panels, seeds):
    rows, audits, replay = [], [], 0.
    for seed in seeds:
        nets = {arm: load_transport(arm, seed) for arm in ARMS}
        spatial = nets[PRIMARY]
        audits.extend(dict(seed=seed, **row) for row in pulse_audit(nets))
        for cohort, (cases, fields) in panels.items():
            meta = pd.DataFrame(cases)[["re", "file", "start"]].rename(columns={"re": "condition", "start": "origin"})
            output = {arm: [] for arm in (*ARMS, RESET, EDITED)}
            for history, raw, truth in fields.cuda().split(BATCH, dim=1):
                x = spatial.design(native, history, raw)
                variants = {arm: net.normalized_correction(x) for arm, net in nets.items()}
                variants.update({
                    RESET: spatial.normalized_correction(x, RESET),
                    EDITED: spatial.normalized_correction(x, "frame_spatial"),
                })
                for arm, correction in variants.items():
                    value = measures(raw+UNIT*correction, truth)
                    output[arm].append(pd.DataFrame({k:v.cpu().numpy() for k,v in value.items()}))
            for arm, frames in output.items():
                rows.append(pd.concat((meta, pd.concat(frames, ignore_index=True)), axis=1)
                            .assign(arm=arm, seed=seed, dataset=cohort))
            if cohort == "development":
                h, raw, _ = fields[:, :BATCH].cuda().contiguous()
                with Trajectory(native) as trace:
                    live, _ = trace.issue(Reference(None), None, h, 0)
                assert trace.calls == 4*len(h)
                expected, actual = [field+spatial.correction(native, h, field) for field in (raw, live)]
                torch.testing.assert_close(expected, actual, rtol=0., atol=1.e-7)
                replay = max(replay, (expected-actual).abs().max().item())
    return pd.concat(rows, ignore_index=True), pd.DataFrame(audits), replay


def run(seeds):
    native = Native()
    source, held = partitions(Episodes("dipred", "fit"))
    roles = {"fit": (source, DENSE_STARTS), "source_selection": (held, 4),
             "development": (Episodes("dipred", "dev"), 4), "historical": (Episodes("dipred", "test"), 4)}
    stock = json.loads((R / f"{RIDGE}_verification.json").read_text())
    panels, counts = {}, {}
    for role, (dataset, count) in roles.items():
        cases = origins(dataset, count)
        assert [[r["file"], r["start"]] for r in cases] == stock["starts"][role]
        data, counts[role] = collect(native, dataset, cases)
        panels[role] = cases, data
        print(role, len(cases), counts[role], flush=True)
    train(native, panels, seeds)
    del panels["fit"]
    current, pulses, replay = score(native, panels, seeds)
    baseline = R / f"{SPLIT}_windows.csv.gz"
    prior = R / f"{SPLIT}_verification.json"
    assert sha(baseline) == json.loads(prior.read_text())["output"]
    old = pd.read_csv(baseline)
    table = pd.concat((current, old[old.arm.isin(REFERENCES) & old.seed.isin((0, *seeds))]), ignore_index=True)
    path = R / f"{TAG}_windows.csv.gz"
    table.to_csv(path, index=False)
    pulses.to_csv(R / f"{TAG}_pulse.csv", index=False)
    paired = summarize(table, PAIRS)
    paired.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)), reference=sha(prior), protocol=sha(PROTOCOL), backbone=sha(CHECKPOINT),
             frames=FRAMES, train_steps=STEPS, batch=BATCH, parameters=CAPACITY, calls=counts,
             replay_max_error=replay, output=sha(path),
             models={str(seed): {arm: sha(checkpoint(arm, seed, TAG)) for arm in ARMS} for seed in seeds}),
        indent=2)+"\n")
    print(paired.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 7))
    run(parser.parse_args().seeds)
