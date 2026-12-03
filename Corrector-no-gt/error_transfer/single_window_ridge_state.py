"""Estimate signed single-window residuals with matched regularized patch readouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .patch_coefficient_state import SIZE, unpatch
from .reflected_residual_training import Reference
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .single_window_residual import (
    BATCH, FRAMES, STEPS, TAG as BASE, collect, fit as fit_simple, load_one, measures,
    origins, predict_cached, stratum_weights, summarize,
)
from .train_signed_field import R, partitions

TAG = "single_window_ridge_state"
MODES = ("ordered", "unordered", "framewise")
LAMBDA = (.0001, .001, .01, .1, 1.)
WIDTH = 6*2*SIZE**2 + 3
OUTPUT = 2*SIZE**2
DENSE_STARTS = 29  # Includes all eight original anchors after rounding.
LEADS = ((1, 5), (6, 10), (11, 15), (16, 20), (1, 20))
PAIRS = (("ordered", "no_corrector"), ("unordered", "no_corrector"), ("framewise", "no_corrector"),
         ("ordered", "unordered"), ("ordered", "framewise"), ("ordered", "ordered_eight"),
         ("ordered", "ordered_misaligned"), ("ordered", "wide_simple"), ("wide_simple", "no_corrector"),
         ("ordered", "simple"), ("simple", "no_corrector"))


def energy_sort(field):
    order = field.square().mean((1, 3, 4)).argsort(dim=1, stable=True)
    return field.gather(2, order[:, None, :, None, None].expand_as(field))


def temporal_fields(history, raw):
    previous = torch.cat((history[:, :, -4:], raw[:, :, :-4]), dim=2)
    tendency = history[:, :, -4:].mean(2, keepdim=True) - history[:, :, -8:-4].mean(2, keepdim=True)
    return raw - previous, tendency.expand_as(raw)


def spatial_fields(raw):
    shape = raw.shape
    n, c, t, h, w = shape
    flat = raw.reshape(n, c*t, h, w)
    pad = F.pad(flat, (1, 1, 1, 1), mode="replicate")
    dx = .5*(pad[..., 1:-1, 2:] - pad[..., 1:-1, :-2])
    dy = .5*(pad[..., 2:, 1:-1] - pad[..., :-2, 1:-1])
    return dx.reshape(shape), dy.reshape(shape)


def features(native, history, raw, mode):
    h, b = ((v-native.mean)/native.std for v in (history, raw))
    if mode == "ordered":
        context = temporal_fields(h, b)
    elif mode == "unordered":
        context = temporal_fields(energy_sort(h), energy_sort(b))
    elif mode == "framewise":
        context = spatial_fields(b)
    else:
        raise ValueError(mode)
    history_mean = h.mean(2, keepdim=True).expand_as(b)
    last_observed = h[:, :, -1:].expand_as(b)
    native_mean = b.mean(2, keepdim=True).expand_as(b)
    field = torch.cat([as_matrix(v) for v in (b, native_mean, history_mean, last_observed, *context)], dim=2)
    n, _, _, p = field.shape
    ny, nx = b.shape[-2]//SIZE, b.shape[-1]//SIZE
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, ny, device=b.device),
                            torch.linspace(-1, 1, nx, device=b.device), indexing="ij")
    position = torch.stack((xx, yy)).reshape(1, 1, 2, p).expand(n, FRAMES, 2, p)
    lead = torch.linspace(-1, 1, FRAMES, device=b.device).view(1, FRAMES, 1, 1).expand(n, FRAMES, 1, p)
    return torch.cat((field, position, lead), dim=2).transpose(2, 3).contiguous()


def reconstruction(projected):
    n, t, patches, width = projected.shape
    assert t == FRAMES and width == OUTPUT and patches == 128
    patch = projected.transpose(2, 3).reshape(n*t, width, 8, 16)
    return unpatch(patch).reshape(n, t, 2, 32, 64).transpose(1, 2).contiguous()


class PatchRidge:
    def __init__(self, center, standard, weight, bias, mode):
        self.center, self.standard, self.weight, self.bias = center, standard, weight, bias
        self.mode = mode

    def correction(self, native, prefix, raw, history_context=None):
        h = prefix if history_context is None else history_context
        x = features(native, h, raw, self.mode)
        return UNIT * reconstruction(((x-self.center)/self.standard) @ self.weight + self.bias)


def moments(native, fields, weights, mode, *, feature_builder=features):
    xsum = torch.zeros(WIDTH, device="cuda", dtype=torch.float64)
    ysum = torch.zeros(OUTPUT, device="cuda", dtype=torch.float64)
    xtx = torch.zeros((WIDTH, WIDTH), device="cuda", dtype=torch.float64)
    xty = torch.zeros((WIDTH, OUTPUT), device="cuda", dtype=torch.float64)
    weights = torch.as_tensor(weights, device="cuda", dtype=torch.float64)
    for start in range(0, fields.shape[1], BATCH):
        batch = slice(start, start+BATCH)
        h, b, velocity = fields[:, batch].cuda().contiguous()
        x = feature_builder(native, h, b, mode).flatten(1, 2).double()
        y = as_matrix((velocity-b)/UNIT).transpose(2, 3).flatten(1, 2).double()
        assert x.shape[2] == WIDTH
        w = (weights[batch] / x.shape[1]).view(-1, 1, 1)
        scaled = x*w
        xsum += scaled.sum((0, 1))
        ysum += (y*w).sum((0, 1))
        x, y = x.flatten(0, 1), y.flatten(0, 1)
        xtx += scaled.flatten(0, 1).T @ x
        xty += scaled.flatten(0, 1).T @ y
    gram = xtx - xsum[:, None]*xsum[None, :]
    cross = xty - xsum[:, None]*ysum[None, :]
    standard = gram.diag().clamp_min(1.e-8).sqrt()
    return gram/(standard[:, None]*standard[None, :]), cross/standard[:, None], xsum, standard, ysum


def bank(native, fit_fields, fit_weights, mode):
    gram, cross, center, scale, bias = moments(native, fit_fields, fit_weights, mode)
    identity = torch.eye(WIDTH, device=gram.device, dtype=gram.dtype)
    return [PatchRidge(center.float(), scale.float(), torch.linalg.solve(gram + penalty*identity, cross).float(),
                       bias.float(), mode) for penalty in LAMBDA]


@torch.inference_mode()
def loss_bank(native, collection, fields, rows, *, feature_builder=features):
    weights = stratum_weights(rows)
    error = []
    for h, b, y in fields.cuda().split(BATCH, dim=1):
        x = feature_builder(native, h, b, collection[0].mode)
        model = collection[0]
        z = (x-model.center)/model.standard
        estimates = []
        for probe in collection:
            p = b + UNIT*reconstruction(z @ probe.weight + probe.bias)
            estimates.append((p-y).square().mean((1, 2, 3, 4)))
        error.append(torch.stack(estimates, dim=1).cpu().numpy())
    return weights @ np.concatenate(error)


def train(native, panels):
    dense_rows, dense = panels["fit"]
    held_rows, held = panels["source_selection"]
    baseline = json.loads((R / f"{BASE}_verification.json").read_text())
    early = set(map(tuple, baseline["starts"]["fit"]))
    prior_idx = [i for i, row in enumerate(dense_rows) if (row["file"], row["start"]) in early]
    assert len(prior_idx) == len(early)
    tables, models = [], {}
    arms = {mode: (mode, dense_rows, dense) for mode in MODES}
    arms["ordered_eight"] = ("ordered", [dense_rows[j] for j in prior_idx], dense[:, prior_idx])
    for arm, (mode, rows, fields) in arms.items():
        candidates = bank(native, fields, stratum_weights(rows), mode)
        values = loss_bank(native, candidates, held, held_rows)
        selected = int(np.argmin(values))
        models[arm] = model = candidates[selected]
        path = ROOT / "weights" / f"{TAG}_{arm}.pt"
        atomic_save(dict(mode=mode, penalty=LAMBDA[selected], backbone=sha(CHECKPOINT),
                         center=model.center.cpu(), standard=model.standard.cpu(),
                         weight=model.weight.cpu(), bias=model.bias.cpu()), path)
        tables += [dict(arm=arm, penalty=penalty, held_mse=float(value), selected=i == selected, fit_cases=len(rows))
                   for i, (penalty, value) in enumerate(zip(LAMBDA, values))]
        print("ridge", arm, LAMBDA[selected], float(values[selected]), flush=True)
    pd.DataFrame(tables).to_csv(R / f"{TAG}_selection.csv", index=False)
    return models


def sign_metrics(correction, residual):
    table = {}
    dims = (1, 2, 3, 4)
    for lo, hi in LEADS:
        r, c = residual[:, :, lo-1:hi], correction[:, :, lo-1:hi]
        scale = r.square()
        strong = scale >= scale.mean(dims, keepdim=True)
        table[f"{lo}_{hi}"] = torch.stack((scale.mean(dims), c.square().mean(dims),
                                          (r*c).mean(dims), (scale*strong*(r*c>0)).mean(dims),
                                          (scale*strong).mean(dims)), dim=1)
    return table


@torch.inference_mode()
def score(native, panels, probes, seeds):
    records, signed, replay = [], [], 0.
    for role, (rows, fields) in panels.items():
        meta = pd.DataFrame(rows)[["re", "file", "start"]].rename(columns={"re": "condition", "start": "origin"})
        partners = np.arange(len(rows))
        for idx in meta.groupby("file").indices.values():
            assert len(idx) > 1
            partners[idx] = np.roll(idx, 1)
        partners = torch.as_tensor(partners, device="cuda")
        fields = fields.cuda()
        if role == "development":
            h, raw, y = fields[:, :BATCH]
            with Trajectory(native) as trace:
                live, _ = trace.issue(Reference(None), None, h, 0)
            assert trace.calls == len(h)*4
            torch.testing.assert_close(live, raw, atol=1.e-7, rtol=0.)
            replay = (live-raw).abs().max().item()
        for seed in seeds:
            competitors = {"simple": load_one("simple", seed), "wide_simple": load_one("wide_simple", seed, tag=TAG)}
            for arm in (*probes, "ordered_misaligned", *competitors, "no_corrector"):
                metrics, sign_rows = [], {f"{lo}_{hi}": [] for lo, hi in LEADS}
                for start in range(0, len(rows), BATCH):
                    select = slice(start, start+BATCH)
                    h, raw, y = fields[:, select]
                    if arm in probes:
                        value = raw + probes[arm].correction(native, h, raw)
                    elif arm == "ordered_misaligned":
                        value = raw + probes["ordered"].correction(native, h, raw, fields[0, partners[select]])
                    elif arm in competitors:
                        value = predict_cached(competitors[arm], native, h, raw)
                    else:
                        value = raw
                    metrics.append(pd.DataFrame({k: v.cpu().numpy() for k, v in measures(value, y).items()}))
                    for band, vector in sign_metrics(value-raw, y-raw).items():
                        sign_rows[band].append(vector)
                records.append(pd.concat((meta, pd.concat(metrics, ignore_index=True)), axis=1).assign(
                    dataset=role, arm=arm, seed=seed))
                for band, vector in sign_rows.items():
                    v = pd.DataFrame(torch.cat(vector).cpu().numpy(),
                                     columns=["residual_energy", "correction_energy", "dot", "signed_mass", "strong_mass"])
                    signed.append(pd.concat((meta, v), axis=1).assign(dataset=role, arm=arm, seed=seed, band=band))
    return pd.concat(records, ignore_index=True), pd.concat(signed, ignore_index=True), replay


def observable(data):
    keys = ["dataset", "arm", "band", "condition"]
    values = ["residual_energy", "correction_energy", "dot", "signed_mass", "strong_mass"]
    files = data.groupby([*keys, "file"])[values].mean()
    result = files.groupby(level=keys).mean().reset_index()
    result["signed_fraction_pct"] = 100 * result.signed_mass / result.strong_mass
    result["net_gain_pct"] = 100 * (2*result["dot"]-result.correction_energy) / result.residual_energy
    magnitude = np.sqrt(result.residual_energy*result.correction_energy)
    result["direction_cosine"] = result["dot"]/magnitude.where(magnitude > 0.)
    return result


def run(seeds):
    native = Native()
    source, held = partitions(Episodes("dipred", "fit"))
    datasets = {"fit": (source,DENSE_STARTS), "source_selection": (held,4),
                "development": (Episodes("dipred","dev"),4), "historical": (Episodes("dipred","test"),4)}
    panels, calls, starts = {}, {}, {}
    for role, (dataset, count) in datasets.items():
        rows = origins(dataset, count)
        fields, calls[role] = collect(native, dataset, rows)
        panels[role] = (rows, fields)
        starts[role] = [[row["file"], row["start"]] for row in rows]
        print(role, len(rows), calls[role], flush=True)
    models = train(native, panels)
    train_rows, dense = panels.pop("fit")
    held_rows, validation = panels["source_selection"]
    fit_simple(native, dense, train_rows, validation, held_rows, seeds, tag=TAG, arms=("wide_simple",))
    results, diagnostics, replay = score(native, panels, models, seeds)
    output = R / f"{TAG}_windows.csv.gz"
    results.to_csv(output, index=False)
    report = summarize(results, PAIRS)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    observable(diagnostics).to_csv(R / f"{TAG}_by_re_lead.csv", index=False)
    diagnostics.to_csv(R / f"{TAG}_sign_windows.csv.gz", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)), calls=calls, starts=starts,
             frames=FRAMES, calls_per_forecast=4, ridge_parameters=(WIDTH+1)*OUTPUT, network_steps=STEPS,
             output=sha(output), replay_difference=replay,
             weights={a: sha(ROOT/"weights"/f"{TAG}_{a}.pt") for a in models}), indent=2) + "\n")
    print(report.query('metric in ["mse","lag4"] and dataset!="source_selection"').round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    run(parser.parse_args().seeds)
