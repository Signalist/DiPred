"""Describe physical residual and velocity differences before training starts."""

from collections import defaultdict

import torch

from research.corrector_transfer_diagnosis.development import keyed_table

from .loss import boundary_differences
from .model import historical_residual
from .protocol import OUT


def norm_product(a, b, axes):
    return (a.square().mean(axes) * b.square().mean(axes)).sqrt()


def fields(data):
    observed, target, native = (value.double() for value in (data.x, data.y, data.p))
    previous = historical_residual(data.x, data.previous_p)
    current = target-native
    boundary = boundary_differences(current, previous)
    return dict(
        true_boundary_first=boundary[0].unsqueeze(2), true_boundary_second_1=boundary[1].unsqueeze(2),
        true_boundary_second_2=boundary[2].unsqueeze(2), true_internal_first=current.diff(dim=2),
        previous_internal_first=previous.diff(dim=2), true_internal_second=current.diff(n=2, dim=2),
        previous_internal_second=previous.diff(n=2, dim=2), previous_lead_19=previous[:, :, 18:19],
        previous_lead_20=previous[:, :, 19:20], current_lead_1=current[:, :, :1],
        current_lead_2=current[:, :, 1:2], observed_flow_boundary=target[:, :, :1]-observed[:, :, -1:],
        native_flow_boundary=native[:, :, :1]-observed[:, :, -1:])


def batches(data):
    groups = defaultdict(list)
    for i, case in enumerate(data.cases):
        track, re, start = case["file"], case["re"], case["start"]
        range_label = "early" if start < 320 else "middle" if start < 460 else "late"
        for key in (("all", "all"), ("trajectory", track), ("re", re), ("time", range_label)):
            groups[key].append(i)
    return groups


@torch.inference_mode()
def boundary_diagnostics(data):
    observed = fields(data)
    left = observed["previous_lead_20"]
    right = observed["current_lead_1"]
    axes = (1, 2, 3, 4)
    left_amp, right_amp = (v.square().sum(1, keepdim=True).sqrt() for v in (left, right))
    centered = [v-v.mean(axes, keepdim=True) for v in (left_amp, right_amp)]
    amp_corr = (centered[0]*centered[1]).mean(axes) / norm_product(*centered, axes).clamp_min(1e-30)
    cosine = (left*right).mean(axes) / norm_product(left, right, axes).clamp_min(1e-30)
    groups = batches(data)
    rows = []
    for name, field in observed.items():
        for channel, tensor in (("all", field), ("u", field[:, :1]), ("v", field[:, 1:])):
            m1, m2 = tensor.mean(axes), tensor.square().mean(axes)
            for (scope, key), idx in groups.items():
                tracks = defaultdict(list)
                for i in idx:
                    tracks[data.cases[i]["file"]].append(i)
                track_mean = lambda values: float(torch.stack([values[j].mean() for j in tracks.values()]).mean())
                mean, energy = track_mean(m1), track_mean(m2)
                rows.append(dict(field=name, group=scope, identity=key, channel=channel, windows=len(idx),
                                 tracks=len(tracks), mean=mean, variance=max(0., energy-mean*mean),
                                 energy=energy, rms=energy**.5, residual_cosine=track_mean(cosine),
                                 amplitude_correlation=track_mean(amp_corr)))
        track_rows = defaultdict(list)
        for i, case in enumerate(data.cases):
            track_rows[case["file"]].append(i)
        spatial = torch.stack([field[idx].square().mean((0, 2)) for idx in track_rows.values()]).mean(0).cpu()
        for channel, tensor in zip(("u", "v"), spatial.tolist()):
            for y, row in enumerate(tensor):
                for x, energy in enumerate(row):
                    rows.append(dict(field=name, group="position", identity="all", channel=channel,
                                     y=y, x=x, windows=len(field), tracks=len(track_rows), energy=energy, rms=energy**.5))
    keyed_table(OUT / "boundary_statistics.csv", rows)
    return rows
