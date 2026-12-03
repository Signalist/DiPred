"""Test whether the 20-frame residual state propagates under local flow conditions."""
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
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_patch_transport import MODES, PATCHES, PatchTransport
from .single_window_residual import BATCH, FRAMES, checkpoint, collect, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import DENSE_STARTS, TAG as RIDGE, reconstruction
from .single_window_split_state import MEAN_WIDTH
from .single_window_transport_tangent import TAG as FIXED, linear_response
from .train_signed_field import R, partitions

TAG = "single_window_condition_transport"
ARMS = {
    "flow_previous": ("spatial_transport", "flow"),
    "flow_current": ("frame_spatial", "flow"),
    "flow_point": ("point_transport", "flow"),
    "lead_previous": ("spatial_transport", "lead"),
    "lead_current": ("frame_spatial", "lead"),
}
PRIMARY = "flow_previous"
EDITS = {"flow_wrong_time": (PRIMARY, "wrong_time"), "flow_edited_current": (PRIMARY, "current"),
         "current_wrong_time": ("flow_current", "wrong_time")}
REFERENCE = ("frame_spatial", "split_ordered", "lead_ordered", "shared_ordered", "wide_simple", "simple", "no_corrector")
PENALTIES = (0.0001, .001, .01, .1, 1., 10., 100.)
BOUND = .65
PER_VELOCITY = MODES//2
TAPS = 5
CONDITIONS = 4
PAIRS = tuple((PRIMARY, arm) for arm in (*[a for a in ARMS if a != PRIMARY],
                                        "flow_wrong_time", "flow_edited_current", *REFERENCE))
PAIRS += tuple(("flow_current", arm) for arm in ("lead_current", "current_wrong_time", "frame_spatial",
                                                 "split_ordered", "wide_simple", "simple", "no_corrector"))


class ConditionalPatchTransport(PatchTransport):
    def __init__(self, arm):
        super().__init__("frame_spatial")
        self.arm = arm
        self.coefficients = nn.Parameter(torch.zeros(PER_VELOCITY, TAPS, CONDITIONS))
        steps = torch.arange(FRAMES, dtype=torch.float32) + .5
        harmonics = torch.cos(torch.pi/FRAMES*steps[:, None]*torch.arange(1, CONDITIONS, dtype=torch.float32))
        self.register_buffer("harmonics", harmonics, persistent=False)

    def context(self, native, raw):
        native_velocity = as_matrix(raw/native.std).reshape(len(raw), FRAMES, 2, -1, PATCHES).mean(dim=3)
        flow = .5 * native_velocity
        lead = self.harmonics[None, :, :, None].expand(len(raw), -1, -1, PATCHES)
        one = torch.ones_like(lead[:, :, :1])
        return {"lead": torch.cat((one, lead), dim=2),
                "flow": torch.cat((one, lead[:, :, :1], flow.tanh()), dim=2)}

    def proposal(self, design):
        variation = self.change(design[..., MEAN_WIDTH:])
        local = (variation @ self.low).transpose(2, 3)
        initial = self.evolve(local, "frame_spatial")
        return variation, local, initial

    def taps(self, context):
        mapped = torch.einsum("btcp,mkc->btmkp", context, self.coefficients)
        l1 = mapped.abs().sum(dim=3, keepdim=True)
        mapped = mapped / (l1/BOUND).clamp_min(1.)
        return mapped.repeat(1, 1, 2, 1, 1)

    def conditional_state(self, initial, context, mode, *, pulse=None):
        taps = self.taps(context)
        if mode == "frame_spatial":
            return initial + (linear_response(initial, self.neighbors, mode)*taps).sum(dim=3)
        states = [initial[:, 0]]
        for i in range(1, FRAMES):
            previous = states[-1]
            if mode == "point_transport":
                shifted = torch.stack((previous, *(previous.roll(k, dims=1) for k in (-1, 1, -2, 2))), dim=2)
            else:
                shifted = F.pad(previous, (0, 1))[..., self.neighbors]
            state = initial[:, i] + (shifted*taps[:, i]).sum(dim=2)
            if pulse is not None and i == pulse[0]:
                state = state + pulse[1]
            states.append(state)
        return torch.stack(states, dim=1)

    def from_inputs(self, design, contexts, *, edit=None):
        mode, context = ARMS[self.arm]
        values = contexts[context]
        if edit == "wrong_time":
            values = torch.cat((values[:, :, :2], values[:, :, 2:].roll(5, dims=1)), dim=2)
        if edit == "current":
            mode = "frame_spatial"
        variation, local, initial = self.proposal(design)
        state = self.conditional_state(initial, values, mode)
        update = (state-local).transpose(2, 3) @ self.low.T
        fluctuation = variation+update
        level = self.level(design[:, :1, :, :MEAN_WIDTH])
        return UNIT*reconstruction(level + (fluctuation-fluctuation.mean(dim=1, keepdim=True)))

    def correction(self, native, history, raw, *, edit=None):
        return self.from_inputs(self.design(native, history, raw), self.context(native, raw), edit=edit)


def load_reference():
    value = torch.load(checkpoint("frame_spatial", 0, FIXED), map_location="cpu")
    return value["model"]


def load_condition(arm):
    value = torch.load(checkpoint(arm, 0, TAG), map_location="cpu")
    assert (value["arm"], value["backbone"]) == (arm, sha(CHECKPOINT))
    net = ConditionalPatchTransport(arm)
    net.load_state_dict(value["model"])
    return net.cuda().eval().requires_grad_(False)


def roles():
    source, held = partitions(Episodes("dipred", "fit"))
    return {"fit": (source, DENSE_STARTS), "source_selection": (held, 4),
            "development": (Episodes("dipred", "dev"), 4), "historical": (Episodes("dipred", "test"), 4)}


@torch.inference_mode()
def moments(net, native, cases, fields):
    p = TAPS*CONDITIONS
    weights = torch.as_tensor(stratum_weights(cases), dtype=torch.float64, device="cuda")
    products = {arm: torch.zeros(PER_VELOCITY, p, p, dtype=torch.float64, device="cuda") for arm in ARMS}
    projections = {arm: value[..., 0].clone() for arm, value in products.items()}
    for start in range(0, len(cases), BATCH):
        h, b, truth = fields[:, start:start+BATCH].cuda()
        _, _, initial = net.proposal(net.design(native, h, b))
        conditions = net.context(native, b)
        y = ((as_matrix((truth-b)/UNIT).transpose(2, 3)) @ net.low).transpose(2, 3) - initial
        y = y-y.mean(dim=1, keepdim=True)
        y = y.reshape(len(h), FRAMES, 2, PER_VELOCITY, PATCHES)
        target = y.permute(3, 0, 1, 2, 4).reshape(PER_VELOCITY, len(h), -1, 1).double()
        w = weights[start:start+len(h)][None, :, None, None] / target.shape[2]
        weighted_y = (target*w).flatten(1, 2)
        neighbors = {m: linear_response(initial, net.neighbors, m) for m in {m for m, _ in ARMS.values()}}
        for arm, (mode, kind) in ARMS.items():
            x = neighbors[mode].unsqueeze(-2) * conditions[kind][:, :, None, None]
            x = (x-x.mean(dim=1, keepdim=True)).reshape(len(h), FRAMES, 2, PER_VELOCITY, p, PATCHES)
            x = x.permute(3, 0, 1, 2, 5, 4).reshape(PER_VELOCITY, len(h), -1, p).double()
            adjoint = x.flatten(1, 2).transpose(1, 2)
            products[arm] += adjoint @ (x*w).flatten(1, 2)
            projections[arm] += (adjoint @ weighted_y).squeeze(-1)
    return products, projections


@torch.inference_mode()
def fit(native, panels):
    base = load_reference()
    net = ConditionalPatchTransport(PRIMARY)
    net.load_state_dict(base, strict=False)
    net = net.cuda().eval().requires_grad_(False)
    gram, cross = moments(net, native, *panels["fit"])
    rows, fields = panels["source_selection"]
    prepared = [(net.design(native, h, b), net.context(native, b), b, y)
                for h, b, y in fields.cuda().split(BATCH, dim=1)]
    weights, summary = stratum_weights(rows), []
    outputs = {}
    for arm in ARMS:
        net.arm = arm
        scale = gram[arm].diagonal(dim1=-2, dim2=-1).clamp_min(1.e-12)
        proposals = [(None, torch.zeros_like(cross[arm]))]
        for penalty in PENALTIES:
            normal = gram[arm] + torch.diag_embed(penalty*scale)
            fitted = torch.linalg.solve(normal, cross[arm].unsqueeze(-1)).squeeze(-1)
            proposals.append((penalty, fitted))
        candidates = []
        for penalty, weights_fit in proposals:
            net.coefficients.copy_(weights_fit.reshape_as(net.coefficients))
            e = [(base+net.from_inputs(design, cond)-truth).square().mean(dim=(1,2,3,4))
                 for design,cond,base,truth in prepared]
            value = float(weights @ torch.cat(e).cpu().numpy())
            source_linear_gain = (2*(cross[arm]*weights_fit).sum() -
                                  (weights_fit.unsqueeze(1) @ gram[arm] @ weights_fit.unsqueeze(-1)).sum())
            candidates.append(dict(arm=arm, penalty=penalty, held_mse=value,
                                   coefficient_norm=float(weights_fit.norm()), source_linear_gain=float(source_linear_gain)))
        best = min(range(len(candidates)), key=lambda i: candidates[i]["held_mse"])
        net.coefficients.copy_(proposals[best][1].reshape_as(net.coefficients))
        atomic_save(dict(arm=arm, backbone=sha(CHECKPOINT), model=net.state_dict()), checkpoint(arm, 0, TAG))
        outputs[arm] = load_condition(arm)
        summary.extend(dict(**candidate, selected=i==best) for i, candidate in enumerate(candidates))
        print(candidates[best], flush=True)
    pd.DataFrame(summary).to_csv(R / f"{TAG}_selection.csv", index=False)
    return outputs


@torch.inference_mode()
def predictions(models, native, h, b):
    shared = models[PRIMARY]
    x, context = shared.design(native, h, b), shared.context(native, b)
    variants = {arm: b+model.from_inputs(x, context) for arm,model in models.items()}
    variants.update({arm: b+models[parent].from_inputs(x, context, edit=edit) for arm,(parent,edit) in EDITS.items()})
    return variants


@torch.inference_mode()
def audit(models, native, history, raw):
    measurements = []
    for arm, model in models.items():
        mode, kind = ARMS[arm]
        context = model.context(native, raw)[kind][:1]
        taps = model.taps(context)
        assert taps.abs().sum(dim=3).max() <= BOUND+1.e-6
        initial = torch.zeros((1, FRAMES, MODES, PATCHES), device=raw.device)
        pulse = torch.zeros_like(initial[:,0])
        pad = 4*16+8
        pulse[..., pad] = 1.
        if mode != "frame_spatial":
            shifted = model.conditional_state(initial, context, mode, pulse=(5,pulse))
            assert shifted[:,:5].count_nonzero() == 0
            assert (shifted[:, 5] == pulse).all()
            next_state = shifted[:, 6].square()
            outside = torch.cat((next_state[..., :pad], next_state[..., pad+1:]), dim=-1).sum().item()
            if mode == "point_transport":
                assert outside == 0.
            local = next_state[..., pad].sum().item()
        else:
            outside, local = np.nan, np.nan
        measurements.append(dict(arm=arm, tap_l1_max=taps.abs().sum(dim=3).max().item(), from_frame=6,
                                 response_frame=7, local_energy=local, other_patch_energy=outside))
    with Trajectory(native) as trace:
        live, _ = trace.issue(Reference(None), None, history, 0)
    assert trace.calls == 4*len(history)
    frozen = predictions(models, native, history, raw)
    actual = predictions(models, native, history, live)
    maximum = max((frozen[arm]-actual[arm]).abs().max().item() for arm in frozen)
    assert maximum < 2.e-7
    return measurements, maximum


@torch.inference_mode()
def score(native, panels, models):
    entries = []
    for role, (cases, fields) in panels.items():
        for i, (h, b, y) in enumerate(fields.cuda().split(BATCH, dim=1)):
            forecasts = predictions(models, native, h, b)
            for arm, prediction in forecasts.items():
                metrics = measures(prediction, y)
                for j, row in enumerate(cases[i*BATCH:i*BATCH+len(h)]):
                    entries.append(dict(dataset=role, file=row["file"], origin=row["start"], condition=row["re"],
                                        seed=0, arm=arm, **{m:v[j].item() for m,v in metrics.items()}))
    return pd.DataFrame(entries)


def run():
    native = Native()
    old = json.loads((R / f"{RIDGE}_verification.json").read_text())
    panels, calls = {}, {}
    for name, (dataset, n) in roles().items():
        cases = origins(dataset, n)
        assert [[r["file"], r["start"]] for r in cases] == old["starts"][name]
        fields, calls[name] = collect(native, dataset, cases)
        panels[name] = cases, fields
        print(name, len(cases), calls[name], flush=True)
    baseline_weight = checkpoint("frame_spatial", 0, FIXED)
    prior = R / f"{FIXED}_verification.json"
    recorded = json.loads(prior.read_text())
    assert sha(baseline_weight) == recorded["models"]["0"]["frame_spatial"]
    models = fit(native, panels)
    del panels["fit"]
    h, b, _ = panels["development"][1][:,:BATCH].cuda().contiguous()
    pulses, consistency = audit(models, native, h, b)
    pd.DataFrame(pulses).to_csv(R / f"{TAG}_audit.csv", index=False)
    fixed = R / f"{FIXED}_windows.csv.gz"
    assert recorded["output"] == sha(fixed)
    reference = pd.read_csv(fixed).query("arm in @REFERENCE")
    current = pd.concat((score(native, panels, models), reference), ignore_index=True)
    path = R / f"{TAG}_windows.csv.gz"
    current.to_csv(path, index=False)
    summary = summarize(current, PAIRS)
    summary.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)), protocol=sha(PROTOCOL), backbone=sha(CHECKPOINT), prior=sha(prior),
             frames=FRAMES, calls=calls, parameters=sum(p.numel() for p in models[PRIMARY].parameters()),
             fitted_parameters=PER_VELOCITY*TAPS*CONDITIONS, max_replay_error=consistency, output=sha(path),
             weights={arm:sha(checkpoint(arm,0,TAG)) for arm in ARMS}), indent=2)+"\n")
    print(summary.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    run()
