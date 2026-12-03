"""Predict one 20-frame residual from features on the original DiPred trajectory."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .signed_field_recurrence import UNIT
from .single_window_residual import (
    BATCH, CHECK_EVERY, FRAMES, STEPS, TAG as STOCK, load_one, measures, origins,
    predict_cached, stratum_weights, summarize,
)
from .train_signed_field import R, partitions

TAG = "single_window_decoder_probe"
ARMS = ("visible", "clean", "latent")
MODES = 5
WIDTH = 8
PAIRS = (("visible", "no_corrector"), ("clean", "visible"), ("latent", "visible"),
         ("latent", "clean"), ("latent", "latent_swapped"), ("latent", "no_corrector"),
         ("latent", "simple"), ("latent", "wide_simple"), ("simple", "no_corrector"))


def extra_channels(field):
    return torch.cat((field, field.unflatten(1, (2, 4, 5)).mean(3).flatten(1, 2)), dim=1)


@torch.inference_mode()
def observe(native, prefix):
    model = native.net.net
    latent, clean = [], []

    def decoder_input(_, args):
        latent.append(F.avg_pool2d(args[0], 2))

    def clean_output(_, args, value):
        clean.append(extra_channels(F.avg_pool2d(value.flatten(1, 2), 2)))

    decoder = model.out.register_forward_pre_hook(decoder_input)
    exposed = model.register_forward_hook(clean_output)
    try:
        with Trajectory(native) as trace:
            raw, _ = trace.issue(Reference(None), None, prefix, 0)
        assert trace.calls == len(prefix)*4 and trace.stages == [99, 66, 33, 0]
    finally:
        decoder.remove()
        exposed.remove()
    assert len(clean) == len(latent) == 4
    normalized = (raw-native.mean)/native.std
    frames = F.avg_pool2d(normalized.flatten(1, 2), 2)
    changes = normalized.diff(dim=2, prepend=normalized[:, :, :1])
    derivative = F.avg_pool2d(changes.flatten(1, 2), 2)
    features = dict(visible=torch.stack((extra_channels(derivative), extra_channels(frames)), dim=1),
                    clean=torch.stack(clean[-2:], dim=1), latent=torch.stack(latent[-2:], dim=1))
    assert all(v.shape[1:] == (2, 48, 16, 32) for v in features.values())
    return raw, features, trace.calls


class WindowReadout(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        t = torch.arange(FRAMES, dtype=torch.float32) + .5
        frequency = torch.arange(MODES, dtype=torch.float32)[:, None]
        self.register_buffer("temporal", torch.cos(math.pi/FRAMES * frequency * t))
        self.encode = nn.Sequential(nn.Conv2d(48, WIDTH, 1), nn.SiLU())
        self.decode = nn.Conv2d(2*WIDTH, WIDTH*MODES, 1)
        self.current = nn.Sequential(nn.Conv3d(4, WIDTH, 3, padding=1), nn.SiLU())
        self.readout = nn.Sequential(nn.Conv3d(2*WIDTH, 9, 3, padding=1), nn.SiLU(),
                                     nn.Conv3d(9, 2, 3, padding=1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, context, features):
        encoded = self.encode(((features - self.center)/self.scale).flatten(0, 1)).flatten(0, 1)
        joined = encoded.reshape(len(context), 2*WIDTH, *features.shape[-2:])
        spatial = self.decode(joined)
        spatial = F.interpolate(spatial, size=context.shape[-2:], mode="bilinear", align_corners=False)
        modal = torch.einsum("bckyx,kt->bctyx", spatial.unflatten(1, (WIDTH, MODES)), self.temporal)
        read = self.current(context.contiguous(memory_format=torch.channels_last_3d))
        return self.readout(torch.cat((read, modal), dim=1).contiguous(memory_format=torch.channels_last_3d))


def weight_path(arm, seed):
    return ROOT / "weights" / f"{TAG}_{arm}_{seed}.pt"


@torch.inference_mode()
def collect(native, dataset, case_rows):
    data = {"prefix": [], "raw": [], "truth": [], **{name: [] for name in ARMS}}
    calls = 0
    for batch in groups(case_rows, BATCH):
        fields = dataset.load(batch, FRAMES)
        prefix = fields[:, :, :FRAMES].contiguous()
        raw, attributes, used = observe(native, prefix)
        calls += used
        for name, value in dict(prefix=prefix, raw=raw, truth=fields[:, :, FRAMES:], **attributes).items():
            data[name].append(value.cpu())
    assert calls == 4*len(case_rows)
    return {name: torch.cat(value) for name, value in data.items()}, calls


def as_input(native, data):
    x, b = ((data[k].cuda() - native.mean)/native.std for k in ("prefix", "raw"))
    return torch.cat((x, b), dim=1)


@torch.inference_mode()
def evaluate(model, x, features, raw, truth):
    return torch.cat([(raw[i:i+BATCH] + UNIT*model(x[i:i+BATCH], features[i:i+BATCH]) -
                       truth[i:i+BATCH]).square().mean((1, 2, 3, 4)) for i in range(0, len(x), BATCH)])


def train(native, fit, held, rows, held_rows, seeds):
    fit = {k: v.cuda() for k, v in fit.items()}
    held = {k: v.cuda() for k, v in held.items()}
    x, hx = as_input(native, fit), as_input(native, held)
    target = (fit["truth"]-fit["raw"])/UNIT
    prob, held_weight = stratum_weights(rows), stratum_weights(held_rows)
    for seed in seeds:
        selected = np.random.default_rng(seed).choice(len(x), (STEPS, BATCH), p=prob)
        selected = torch.as_tensor(selected, device="cuda")
        for arm in ARMS:
            features = fit[arm]
            shape = (1, 2, 48, 1, 1)
            center = features.mean((0, 3, 4)).reshape(shape)
            scale = features.std((0, 3, 4), unbiased=False).clamp_min(1.e-4).reshape(shape)
            torch.manual_seed(seed)
            model = WindowReadout(center, scale).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=1.e-4)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00012)
            curve = []
            for j, idx in enumerate(selected, 1):
                optimizer.zero_grad(set_to_none=True)
                error = model(x[idx], features[idx]) - target[idx]
                error.square().mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optimizer.step()
                decay.step()
                if j % CHECK_EVERY == 0:
                    mse = evaluate(model.eval(), hx, held[arm], held["raw"], held["truth"])
                    value = float(mse.cpu().numpy() @ held_weight)
                    if not curve or value < min(row["held_mse"] for row in curve):
                        atomic_save(dict(arm=arm, seed=seed, backbone=sha(CHECKPOINT), step=j, held_mse=value,
                                         model=model.state_dict()), weight_path(arm, seed))
                    curve.append(dict(step=j, held_mse=value))
                    model.train()
            pd.DataFrame(curve).to_csv(R / f"{TAG}_{arm}_{seed}_curve.csv", index=False)
            print(seed, arm, min(row["held_mse"] for row in curve), flush=True)


def load_decoder(arm, seed):
    saved = torch.load(weight_path(arm, seed), map_location="cpu")
    assert (saved["arm"], saved["seed"], saved["backbone"]) == (arm, seed, sha(CHECKPOINT))
    model = WindowReadout(saved["model"]["center"], saved["model"]["scale"]).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved["model"])
    return model


@torch.inference_mode()
def score(native, panels, seeds):
    tables, max_error = [], 0.
    for seed in seeds:
        nets = {arm: load_decoder(arm, seed) for arm in ARMS}
        simple, wide = load_one("simple", seed), load_one("wide_simple", seed)
        for role, (rows, fields) in panels.items():
            data = {k: v.cuda() for k, v in fields.items()}
            x = as_input(native, data)
            meta = pd.DataFrame(rows)[["re", "file", "start"]].rename(columns={"re": "condition", "start": "origin"})
            partner = np.arange(len(meta))
            for indices in meta.groupby("file").indices.values():
                assert len(indices) > 1
                partner[indices] = np.roll(indices, 1)
            partner = torch.as_tensor(partner, device="cuda")
            for arm in (*ARMS, "latent_swapped", "simple", "wide_simple", "no_corrector"):
                measurements = []
                for first in range(0, len(x), BATCH):
                    selected = slice(first, first + BATCH)
                    h, raw, y = (data[k][selected] for k in ("prefix", "raw", "truth"))
                    if arm in ARMS:
                        released = raw + UNIT*nets[arm](x[selected], data[arm][selected])
                    elif arm == "latent_swapped":
                        released = raw + UNIT*nets["latent"](x[selected], data["latent"][partner[selected]])
                    elif arm == "no_corrector":
                        released = raw
                    else:
                        released = predict_cached(simple if arm == "simple" else wide, native, h, raw)
                    measurements.append(pd.DataFrame({k: v.cpu().numpy() for k, v in measures(released, y).items()}))
                table = pd.concat(measurements, ignore_index=True)
                tables.append(pd.concat((meta, table), axis=1).assign(seed=seed, dataset=role, arm=arm))
            if role == "development":
                prefix = data["prefix"][:BATCH].contiguous()
                raw, features, _ = observe(native, prefix)
                live = raw + UNIT*nets["latent"](x[:BATCH], features["latent"])
                stored = data["raw"][:BATCH] + UNIT*nets["latent"](x[:BATCH], data["latent"][:BATCH])
                torch.testing.assert_close(live, stored, rtol=0., atol=1.e-7)
                max_error = max(max_error, (live-stored).abs().max().item())
    return pd.concat(tables, ignore_index=True), max_error


def run(seeds):
    native = Native()
    fit, held = partitions(Episodes("dipred", "fit"))
    datasets = {"fit": (fit, 8), "source_selection": (held, 4),
                "development": (Episodes("dipred", "dev"), 4), "historical": (Episodes("dipred", "test"), 4)}
    baseline = json.loads((R / f"{STOCK}_verification.json").read_text())
    data, calls = {}, {}
    for role, (dataset, count) in datasets.items():
        rows = origins(dataset, count)
        assert [[r["file"], r["start"]] for r in rows] == baseline["starts"][role]
        fields, calls[role] = collect(native, dataset, rows)
        data[role] = (rows, fields)
        print(role, len(rows), calls[role], flush=True)
    training, observed = data.pop("fit")
    selection, validation = data["source_selection"]
    train(native, observed, validation, training, selection, seeds)
    rows, replay = score(native, data, seeds)
    raw = R / f"{TAG}_windows.csv.gz"
    rows.to_csv(raw, index=False)
    report = summarize(rows, PAIRS)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
             weights={str(s): {a: sha(weight_path(a, s)) for a in ARMS} for s in seeds},
             input_frames=FRAMES, output_frames=FRAMES, calls_per_forecast=4, frozen_field_calls=calls,
             readout_parameters=sum(p.numel() for p in load_decoder("latent", seeds[0]).parameters()),
             input_labels=[33, 0], output=sha(raw), replay_difference=replay), indent=2) + "\n")
    print(report.query('metric in ["mse","lag4"] and dataset!="source_selection"').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    run(parser.parse_args().seeds)
