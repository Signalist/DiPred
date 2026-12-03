"""Estimate within-window transport from the source residual's local linear response."""
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes
from .full_residual_train import atomic_save
from .patch_coefficient_state import SIZE
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_patch_transport import (
    ARMS, CAPACITY, EDITED, MODES, PAIRS, PATCHES, PRIMARY, REFERENCES, RESET,
    PatchTransport, feature_cache, pulse_audit, validation,
)
from .single_window_residual import BATCH, FRAMES, checkpoint, collect, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import DENSE_STARTS, TAG as RIDGE
from .single_window_split_state import MEAN_WIDTH, TAG as SPLIT, path_for
from .train_signed_field import R, partitions

TAG = "single_window_transport_tangent"
PENALTIES = (0., 1.e-4, 1.e-3, .01, .1, 1., 10.)
MODES_PER_VELOCITY = MODES//2


def spatial_sources(previous, neighbors):
    return torch.nn.functional.pad(previous, (0, 1))[..., neighbors]


def linear_response(innovation, neighbors, arm):
    if arm == "frame_spatial":
        driver = innovation
    else:
        driver = torch.cat((torch.zeros_like(innovation[:, :1]), innovation[:, :-1]), dim=1)
    if arm == "point_transport":
        return torch.stack((driver, *(driver.roll(k, dims=2) for k in (-1, 1, -2, 2))), dim=3)
    return spatial_sources(driver, neighbors)


@torch.no_grad()
def statistics(model, native, cases, fields):
    weight = torch.as_tensor(stratum_weights(cases), device="cuda", dtype=torch.float64)
    gram = torch.zeros(MODES_PER_VELOCITY, 5, 5, device="cuda", dtype=torch.float64)
    gt = {arm: torch.zeros_like(gram) for arm in ARMS}
    cross = {arm: torch.zeros_like(gram[..., 0]) for arm in ARMS}
    for start in range(0, len(cases), BATCH):
        h, raw, truth = fields[:, start:start+BATCH].cuda()
        design = model.design(native, h, raw)
        innovation = (model.change(design[..., MEAN_WIDTH:]) @ model.low).transpose(2, 3)
        low_target = ((as_matrix((truth-raw)/UNIT).transpose(2, 3)) @ model.low).transpose(2, 3)
        residual = low_target - innovation
        target = (residual-residual.mean(dim=1, keepdim=True)).reshape(-1, FRAMES, 2, MODES_PER_VELOCITY, PATCHES)
        target = target.permute(3, 0, 1, 2, 4).reshape(MODES_PER_VELOCITY, len(h), -1, 1).double()
        weighted = target*weight[start:start+len(h)][None, :, None, None]/target.shape[2]
        for arm in ARMS:
            dx = linear_response(innovation, model.neighbors, arm)
            dx = (dx-dx.mean(dim=1, keepdim=True)).reshape(-1, FRAMES, 2, MODES_PER_VELOCITY, 5, PATCHES)
            dx = dx.permute(3, 0, 1, 2, 5, 4).reshape(MODES_PER_VELOCITY, len(h), -1, 5).double()
            flat = dx.flatten(1, 2).transpose(1, 2)
            cross[arm] += (flat @ weighted.flatten(1, 2)).squeeze(-1)
            dx = dx*(weight[start:start+len(h)][None, :, None, None]/dx.shape[2])
            gt[arm] += flat @ dx.flatten(1, 2)
    return gt, cross


@torch.no_grad()
def set_kernel(model, kernel):
    norm = kernel.abs().sum(dim=1, keepdim=True)
    kernel = kernel / (norm/.70).clamp_min(1.)
    model.stencil.copy_(kernel/(.85-kernel.abs().sum(dim=1, keepdim=True)))


def fit(native, panels):
    state = torch.load(path_for("split_ordered"), map_location="cpu")
    model = PatchTransport(PRIMARY)
    model.initialize(state)
    model = model.cuda()
    assert model.low.shape == (2*SIZE**2, MODES)
    gram, cross = statistics(model, native, *panels["fit"])
    cases, fields = panels["source_selection"]
    held = feature_cache(model, native, fields)
    weights = stratum_weights(cases)
    table, nets = [], {}
    for arm in ARMS:
        model = PatchTransport(arm)
        model.initialize(state)
        model = model.cuda().eval().requires_grad_(False)
        scale = gram[arm].diagonal(dim1=-2, dim2=-1).clamp_min(1.e-12)
        candidates = [(None, torch.zeros_like(cross[arm]))]
        for penalty in PENALTIES:
            matrix = gram[arm] + torch.diag_embed(penalty*scale)
            kernel = torch.linalg.solve(matrix, cross[arm].unsqueeze(-1)).squeeze(-1)
            candidates.append((penalty, kernel))
        values = []
        for penalty, kernel in candidates:
            set_kernel(model, kernel)
            values.append(dict(arm=arm, penalty=penalty, held_mse=validation(model, held, weights),
                               kernel_norm=model.kernel().abs().sum(dim=1).max().item()))
        best = min(range(len(values)), key=lambda i: values[i]["held_mse"])
        set_kernel(model, candidates[best][1])
        path = checkpoint(arm, 0, TAG)
        atomic_save(dict(arm=arm, seed=0, backbone=sha(CHECKPOINT), steps=0, model=model.state_dict()), path)
        table.extend(dict(**row, selected=i == best) for i, row in enumerate(values))
        nets[arm] = model
        print(arm, values[best], flush=True)
    pd.DataFrame(table).to_csv(R / f"{TAG}_selection.csv", index=False)
    return nets


@torch.inference_mode()
def score(native, panels, models):
    rows = []
    spatial = models[PRIMARY]
    for role, (cases, data) in panels.items():
        for start in range(0, len(cases), BATCH):
            h, b, y = data[:, start:start+BATCH].cuda()
            design = spatial.design(native, h, b)
            variants = {arm: model.normalized_correction(design) for arm, model in models.items()}
            variants[RESET] = spatial.normalized_correction(design, RESET)
            variants[EDITED] = spatial.normalized_correction(design, "frame_spatial")
            for arm, out in variants.items():
                stats = measures(b+UNIT*out, y)
                for i, case in enumerate(cases[start:start+len(h)]):
                    rows.append(dict(dataset=role, arm=arm, seed=0, origin=case["start"], file=case["file"],
                                     condition=case["re"], **{k:v[i].item() for k,v in stats.items()}))
    return pd.DataFrame(rows)


def run():
    native = Native()
    source, held = partitions(Episodes("dipred", "fit"))
    roles = {"fit": (source, DENSE_STARTS), "source_selection": (held, 4),
             "development": (Episodes("dipred", "dev"), 4), "historical": (Episodes("dipred", "test"), 4)}
    stock = json.loads((R / f"{RIDGE}_verification.json").read_text())
    panels, calls = {}, {}
    for role, (dataset, count) in roles.items():
        rows = origins(dataset, count)
        assert [[r["file"], r["start"]] for r in rows] == stock["starts"][role]
        records, calls[role] = collect(native, dataset, rows)
        panels[role] = rows, records
        print(role, len(rows), calls[role], flush=True)
    models = fit(native, panels)
    del panels["fit"]
    new = score(native, panels, models)
    prior = R / f"{SPLIT}_verification.json"
    old_path = R / f"{SPLIT}_windows.csv.gz"
    assert sha(old_path) == json.loads(prior.read_text())["output"]
    old = pd.read_csv(old_path)
    path = R / f"{TAG}_windows.csv.gz"
    table = pd.concat((new, old[old.arm.isin(REFERENCES)]), ignore_index=True)
    table.to_csv(path, index=False)
    pd.DataFrame(pulse_audit(models)).to_csv(R / f"{TAG}_pulse.csv", index=False)
    report = summarize(table, PAIRS)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)), reference=sha(prior), protocol=sha(PROTOCOL), backbone=sha(CHECKPOINT),
             frames=FRAMES, parameters=CAPACITY, fitted_parameters=20, calls=calls, output=sha(path),
             models={"0": {arm: sha(checkpoint(arm, 0, TAG)) for arm in ARMS}}), indent=2)+"\n")
    print(report.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    run()
