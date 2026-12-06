"""Fit true residual projections and measure held physical correction risk."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired
from error_type_model import ANCHORS, ARMS, contrast_axes, lag
from fit_error_types import SCREEN, restore, tensors
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from oracle_error_axes import cells
from readout_data import FIT, VALID
from score_directions import IDS


METHODS = ("raw", *ARMS)
RIDGE = .01


def pool(clip, encoded=False):
    patch = (5, 4, 8) if encoded else (5, 8, 16)
    return F.avg_pool3d(clip.float(), patch).movedim(1, -1)


def targets(context, center, y, scale):
    directions = contrast_axes(center, context, context.new_ones(len(context)))
    error = cells(y - center, 5, (8, 16))
    basis, strengths, valid = [], [], []
    for vector in directions:
        v = cells(vector, 5, (8, 16))
        strengths.append(v.square().mean(-1).sqrt())
        for previous in basis:
            v = v - previous * (v * previous).mean(-1, keepdim=True)
        length = v.square().mean(-1, keepdim=True).sqrt()
        useful = length > torch.maximum(strengths[-1].unsqueeze(-1) * 1e-4, v.new_tensor(2e-7))
        basis.append(torch.where(useful, v / length.clamp_min(1e-10), 0.0))
        valid.append(useful.squeeze(-1))
    projection = torch.stack([(v * error).mean(-1) for v in basis], dim=-1)
    return (projection, error.square().mean(-1), torch.stack(valid, -1),
            torch.stack(strengths, -1).div(scale).asinh())


def common(x, center, other, native, raw_support, scale, energies):
    last = x[:, :, -1:]
    motion = last - x[:, :, -5:-4]
    earlier = last - x.mean(dim=2, keepdim=True)
    signals = (center-last, native-center, other-center, center-lag(center,x,1), center-lag(center,x,4),
               raw_support.expand_as(center), motion.expand_as(center), earlier.expand_as(center))
    whole = torch.cat(signals, dim=1).div(scale).asinh()
    base = torch.cat((pool(whole), pool(whole.square()).sqrt(), energies), dim=-1)
    coord = torch.linspace(.125, .875, 4, device=base.device)
    grids = torch.meshgrid(coord, coord, coord, indexing="ij")
    position = torch.stack(grids, -1).expand(len(x), -1, -1, -1, -1)
    return torch.cat((base, position), -1)


@torch.inference_mode()
def extract(data, file_table, models):
    out = {a: dict(values=[], baseline=[], mask=[], features={m: [] for m in METHODS}) for a in ANCHORS}
    for i in range(0, len(file_table), 12):
        x, h, combo, q, y = tensors(data, slice(i, i+12))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            observed = {m: model.observation_context(x) for m, model in models.items()}
        raw = observed["aligned"][1]
        for a, center, other in zip(ANCHORS, (h, combo), (combo, h)):
            scale = models["aligned"].scale
            target, initial, valid, energies = targets(x, center, y, scale)
            direct = common(x, center, other, q, raw, scale, energies)
            out[a]["values"].append(target.cpu())
            out[a]["baseline"].append(initial.cpu())
            out[a]["mask"].append(valid.cpu())
            out[a]["features"]["raw"].append(direct.cpu())
            for name, model in models.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    query = model.observer.encode(x, center)
                current = pool(query, encoded=True)
                s = observed[name][0].expand(-1, -1, 20, -1, -1)
                features = torch.cat((direct, pool(s, encoded=True), current), dim=-1)
                out[a]["features"][name].append(features.cpu())
    return {a: dict(values=torch.cat(z["values"]), baseline=torch.cat(z["baseline"]), mask=torch.cat(z["mask"]),
                    features={k: torch.cat(v) for k, v in z["features"].items()}) for a, z in out.items()}


def regress(x, y, mask, window_weight, query):
    shape = query.shape
    x = x.flatten(0, -2).double().cuda()
    y = y.reshape(-1, 3).double().cuda()
    mask = mask.reshape(-1, 3).cuda()
    q = query.flatten(0, -2).double().cuda()
    w = window_weight.repeat_interleave(64).cuda()
    mean = (x.T @ w) / w.sum()
    deviation = ((x - mean).square().T @ w / w.sum()).sqrt().clamp_min(1e-6)
    X = torch.cat((torch.ones_like(x[:, :1]), (x - mean) / deviation), 1)
    Q = torch.cat((torch.ones_like(q[:, :1]), (q - mean) / deviation), 1)
    outputs, coefficients = [], []
    eye = torch.eye(X.shape[-1], device=X.device, dtype=X.dtype)
    penalty = eye * RIDGE
    penalty[0, 0] = 0
    for i in range(y.shape[-1]):
        active = w * mask[:, i]
        local = X.T * (active / active.sum().clamp_min(1))
        beta = torch.linalg.solve(local @ X + penalty + eye * 1e-12, local @ y[:, i])
        coefficients.append(beta.tolist())
        outputs.append(Q @ beta)
    return torch.stack(outputs, -1).reshape(*shape[:-1], 3).cpu(), dict(
        offset=mean.tolist(), scale=deviation.tolist(), coefficients=coefficients)


def score(table, anchor, method, estimate, expected, mask, baseline):
    pred = estimate * mask
    plus = (pred.square() - 2 * pred * expected).sum(-1)
    oracle = baseline - expected.square().sum(-1)
    hit = ((pred * expected) > 0).float() * mask
    local = dict(mse=baseline+plus, fixed_mse=baseline, oracle_mse=oracle,
                 projection_error=(pred-expected).square().sum(-1), energy=pred.square().sum(-1),
                 alignment=(pred*expected).sum(-1), sign_accuracy=hit.sum(-1) / mask.sum(-1).clamp_min(1))
    stats = [v.mean((1, 2, 3)).tolist() for v in local.values()]
    records = table.to_dict("records")
    rows = [dict(info, anchor=anchor, arm=method, **dict(zip(local, values)))
            for info, values in zip(records, zip(*stats))]
    detailed = []
    for axis, label in enumerate(("phase", "attenuation", "shear")):
        p, e = pred[..., axis], expected[..., axis]
        values = (mask[..., axis].float(), e.square(), p.square(), p*e, hit[..., axis])
        metrics = [v.mean((1, 2, 3)).tolist() for v in values]
        names = ("valid", "true_energy", "estimated_energy", "signed_alignment", "sign_accuracy")
        detailed.extend(dict(info, anchor=anchor, arm=method, axis=label, **dict(zip(names, values)))
                        for info, values in zip(records, zip(*metrics)))
    return rows, detailed


def main(a):
    device()
    native_defaults()
    fitted = {name: restore(a.output, a.seed, name) for name in ARMS}
    models = {k: pair[0] for k, pair in fitted.items()}
    subsets = {}
    for label, roles in (("fit", FIT), ("development", VALID)):
        data, table, identity = load_pool(roles)
        subsets[label] = (extract(data, table, models), table, identity)
        del data
    fit, training, _ = subsets["fit"]
    val, hold, _ = subsets["development"]
    assert not set(training.file).intersection(hold.file)
    mask = training.domain.eq("source").to_numpy()
    weights = torch.tensor(np.where(mask, .5/mask.sum(), .5/(~mask).sum()), dtype=torch.double)
    rows, components, parameters = [], [], {}
    for a_name in ANCHORS:
        learn, test = fit[a_name], val[a_name]
        for m in METHODS:
            yhat, parameters[f"{a_name}:{m}"] = regress(learn["features"][m], learn["values"], learn["mask"],
                                                        weights, test["features"][m])
            entries, detail = score(hold, a_name, m, yhat, test["values"], test["mask"], test["baseline"])
            rows.extend(entries)
            components.extend(detail)
    out = pd.DataFrame(rows)
    assert len(out) == 3720 and not out.duplicated(IDS + ["anchor", "arm"]).any()
    assert np.isfinite(out.mse).all()
    out.to_csv(a.output / "estimability_windows.csv.gz", index=False)
    pd.DataFrame(components).to_csv(a.output / "estimability_axes.csv.gz", index=False)
    result = []
    for (a_name, domain), part in out.groupby(["anchor", "domain"]):
        fixed = part[part.arm.eq("raw")].assign(arm="fixed", mse=lambda p: p.fixed_mse)
        compared = pd.concat((part, fixed))
        for m in METHODS:
            for ref in ("fixed", *METHODS):
                if m != ref:
                    result.append(dict(anchor=a_name, domain=domain, arm=m, reference=ref,
                                       **paired(compared, "mse", "arm", m, ref)))
    pd.DataFrame(result).to_csv(a.output / "estimability_paired.csv", index=False)
    (a.output / "estimability_coefficients.json").write_text(json.dumps(parameters, separators=(",", ":")) + "\n")
    (a.output / "estimability_receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), backbone_calls=0, independent_confirmation_opened=0,
        ridge=RIDGE, training_windows=len(training), development_windows=len(hold),
        feature_encoder_weights={k: v[1]["observer_weight"] for k, v in fitted.items()},
        data={k: v[2] for k, v in subsets.items()},
    ), indent=2) + "\n")
    print("Verified signed projection fits on", len(training), "train and", len(hold), "development windows.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
