"""Learn independent window-mean and frame-varying parts of the 20-frame residual."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .signed_field_recurrence import UNIT
from .single_window_lead_state import TAG as LEAD, make_basis
from .single_window_residual import BATCH, FRAMES, collect, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import (
    DENSE_STARTS, LAMBDA, OUTPUT, TAG as SHARED, WIDTH, features, moments, reconstruction,
)
from .train_signed_field import R, partitions

TAG = "single_window_split_state"
ARMS = ("split_ordered", "split_unordered", "split_framewise", "split_scrambled")
PAIRS = (("split_ordered", "lead_ordered"), ("split_ordered", "shared_ordered"),
         ("split_ordered", "split_unordered"), ("split_ordered", "split_framewise"),
         ("split_ordered", "split_scrambled"), ("split_ordered", "edited_split"),
         ("split_ordered", "no_corrector"), ("split_ordered", "simple"),
         ("split_ordered", "wide_simple"), ("split_framewise", "wide_simple"))
REFERENCES = ("lead_ordered", "shared_ordered", "simple", "wide_simple", "no_corrector")
MEAN_WIDTH = 114


def split_features(x, basis, scrambled=False):
    common, low, phase, permutation = basis
    if scrambled:
        phase = phase[permutation]
    raw, raw_mean, history, last, lag, trend = x[..., :6*OUTPUT].split(OUTPUT, dim=-1)
    position, lead = x[..., 6*OUTPUT:6*OUTPUT+2], x[..., -1:]

    lead_terms = []
    for field in (lag, trend):
        coefficients = field @ low
        lead_terms.extend(coefficients * value[:, None, None] for value in phase.unbind(dim=1))
    dynamics = torch.cat((raw, lag @ common, *lead_terms, lead), dim=-1)
    dynamics = dynamics - dynamics.mean(dim=1, keepdim=True)

    constant = torch.cat((raw_mean[:, :1], history[:, :1], last[:, :1],
                          lag.mean(dim=1, keepdim=True) @ low, trend.mean(dim=1, keepdim=True) @ low,
                          position[:, :1]), dim=-1)
    return torch.cat((constant.expand(-1, FRAMES, -1, -1), dynamics), dim=-1)


def builder(arm, device):
    basis = make_basis(device)
    scrambled = arm == "split_scrambled"
    mode = "ordered" if scrambled else arm[6:]

    def design(native, history, raw, _, *, edit=False):
        return split_features(features(native, history, raw, mode), basis, scrambled or edit)

    return design


class SplitRidge:
    def __init__(self, center, standard, weight, bias, arm):
        self.center, self.standard, self.weight, self.bias = center, standard, weight, bias
        self.mode = arm
        self.design = builder(arm, weight.device)

    def project(self, design):
        normalized = (design-self.center)/self.standard
        level = normalized[:, :1, :, :MEAN_WIDTH] @ self.weight[:MEAN_WIDTH] + self.bias
        variation = normalized[..., MEAN_WIDTH:] @ self.weight[MEAN_WIDTH:]
        return UNIT * reconstruction(level + (variation-variation.mean(dim=1, keepdim=True)))

    def correction(self, native, history, raw, *, edited=False):
        return self.project(self.design(native, history, raw, self.mode, edit=edited))


def path_for(arm):
    return ROOT / "weights" / f"{TAG}_{arm}.pt"


def load_split(arm):
    value = torch.load(path_for(arm), map_location="cuda")
    assert (value["arm"], value["backbone"]) == (arm, sha(CHECKPOINT))
    return SplitRidge(value["center"], value["standard"], value["weight"], value["bias"], arm)


def check_projection():
    basis = make_basis("cpu")
    generator = torch.Generator().manual_seed(406)
    x = torch.randn(2, FRAMES, 128, WIDTH, generator=generator)
    aligned, edited = (split_features(x, basis, flag) for flag in (False, True))
    assert aligned.shape == x.shape == edited.shape
    torch.testing.assert_close(aligned[..., :MEAN_WIDTH], edited[..., :MEAN_WIDTH], rtol=0., atol=0.)
    for value in (aligned, edited):
        constant = value[..., :MEAN_WIDTH]
        torch.testing.assert_close(constant, constant[:, :1].expand_as(constant), rtol=0., atol=0.)
        means = value[..., MEAN_WIDTH:].mean(dim=1)
        torch.testing.assert_close(means, torch.zeros_like(means), rtol=0., atol=2.e-7)
    assert (aligned - edited).abs().max() > 0


@torch.inference_mode()
def held_losses(native, models, fields, rows):
    errors = []
    for history, raw, truth in fields.cuda().split(BATCH, dim=1):
        model = models[0]
        design = model.design(native, history, raw, model.mode)
        losses = [(raw+probe.project(design)-truth).square().mean(dim=(1, 2, 3, 4)) for probe in models]
        errors.append(torch.stack(losses, dim=1).cpu().numpy())
    return stratum_weights(rows) @ np.concatenate(errors)


def fit(native, panels):
    fit_rows, fit_fields = panels["fit"]
    held_rows, held_fields = panels["source_selection"]
    fit_weights = stratum_weights(fit_rows)
    selection = []
    for arm in ARMS:
        design = builder(arm, "cuda")
        gram, cross, center, scale, bias = moments(native, fit_fields, fit_weights, arm, feature_builder=design)
        # Constant and zero-mean columns have zero cross-moments over physical time.
        overlap = gram[:MEAN_WIDTH, MEAN_WIDTH:].abs().max().item()
        assert overlap < 1.e-6, overlap
        gram[:MEAN_WIDTH, MEAN_WIDTH:] = 0.
        gram[MEAN_WIDTH:, :MEAN_WIDTH] = 0.
        eye = torch.eye(WIDTH, device=gram.device, dtype=gram.dtype)
        models = [SplitRidge(center.float(), scale.float(), torch.linalg.solve(gram+penalty*eye, cross).float(),
                             bias.float(), arm) for penalty in LAMBDA]
        loss = held_losses(native, models, held_fields, held_rows)
        best = int(loss.argmin())
        model = models[best]
        atomic_save(dict(arm=arm, backbone=sha(CHECKPOINT), penalty=LAMBDA[best], cross_block=overlap,
                         center=model.center.cpu(), standard=model.standard.cpu(), weight=model.weight.cpu(),
                         bias=model.bias.cpu()), path_for(arm))
        selection.extend(dict(arm=arm, penalty=p, mse=float(v), selected=i==best, cross_block=overlap)
                         for i, (p, v) in enumerate(zip(LAMBDA, loss)))
        print(arm, LAMBDA[best], float(loss[best]), overlap, flush=True)
    pd.DataFrame(selection).to_csv(R / f"{TAG}_selection.csv", index=False)


def predictions(native, history, raw, models):
    result = {arm: raw+model.correction(native, history, raw) for arm, model in models.items()}
    result["edited_split"] = raw+models["split_ordered"].correction(native, history, raw, edited=True)
    return result


@torch.inference_mode()
def score(native, panels):
    nets = {arm: load_split(arm) for arm in ARMS}
    rows = []
    for cohort, (cases, tensors) in panels.items():
        meta = pd.DataFrame(cases)[["re", "file", "start"]].rename(columns={"re": "condition", "start": "origin"})
        outputs = {arm: [] for arm in (*ARMS, "edited_split")}
        for h, b, y in tensors.cuda().split(BATCH, dim=1):
            forecasts = predictions(native, h, b, nets)
            delta = (forecasts["split_ordered"]-forecasts["edited_split"]).mean(dim=2)
            torch.testing.assert_close(delta, torch.zeros_like(delta), rtol=0., atol=1.e-7)
            for arm, forecast in forecasts.items():
                outputs[arm].append(pd.DataFrame({k:v.cpu().numpy() for k,v in measures(forecast, y).items()}))
        for arm, values in outputs.items():
            rows.append(pd.concat((meta, pd.concat(values, ignore_index=True)), axis=1)
                        .assign(dataset=cohort, arm=arm, seed=0))
    h, stored, _ = panels["development"][1][:, :BATCH].cuda().contiguous()
    with Trajectory(native) as trace:
        raw, _ = trace.issue(Reference(None), None, h, 0)
    assert trace.calls == 4*len(h)
    a, b = [item+nets["split_ordered"].correction(native, h, item) for item in (raw, stored)]
    torch.testing.assert_close(a, b, rtol=0., atol=1.e-7)
    return pd.concat(rows, ignore_index=True), (a-b).abs().max().item()


def run():
    check_projection()
    native = Native()
    source, held = partitions(Episodes("dipred", "fit"))
    datasets = {"fit": (source, DENSE_STARTS), "source_selection": (held, 4),
                "development": (Episodes("dipred", "dev"), 4), "historical": (Episodes("dipred", "test"), 4)}
    previous = json.loads((R / f"{SHARED}_verification.json").read_text())
    panels, counts = {}, {}
    for role, (dataset, count) in datasets.items():
        rows = origins(dataset, count)
        assert [[row["file"], row["start"]] for row in rows] == previous["starts"][role]
        tensors, counts[role] = collect(native, dataset, rows)
        panels[role] = rows, tensors
        print(role, len(rows), counts[role], flush=True)
    fit(native, panels)
    del panels["fit"]
    scored, replay = score(native, panels)
    lead = R / f"{LEAD}_verification.json"
    prior_windows = R / f"{LEAD}_windows.csv.gz"
    assert sha(prior_windows) == json.loads(lead.read_text())["output"]
    prior = pd.read_csv(prior_windows)
    result = pd.concat((scored, prior[prior.arm.isin(REFERENCES)]), ignore_index=True)
    output = R / f"{TAG}_windows.csv.gz"
    result.to_csv(output, index=False)
    report = summarize(result, PAIRS)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)), comparison=sha(lead),
             frames=FRAMES, parameters=(WIDTH+1)*OUTPUT, mean_columns=MEAN_WIDTH, calls_per_forecast=4,
             frozen_field_calls=counts, replay_max_error=replay, output=sha(output),
             weights={arm:sha(path_for(arm)) for arm in ARMS}), indent=2)+"\n")
    print(report.query('metric in ["mse", "lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
