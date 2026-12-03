"""Measure the frozen forecast's response to a physical transverse reflection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference
from .phase_child_observer import keys

TAG = "transverse_reflection"
R = ROOT/"results"
PULSES = (0, 20, 80, 160)
FRAMES = 20
BATCH = 4
DIM = (1, 2, 3, 4)


def reflect(field):
    """Reflect grid rows and negate the transverse vector component."""
    parity = field.new_tensor((1., -1.))[None, :, None, None, None]
    return (field.flip(-2)*parity).contiguous()


def divergence(field):
    u, v = field.unbind(1)
    return (.5*(u[..., 1:-1, 2:]-u[..., 1:-1, :-2])
            + .5*(v[..., 2:, 1:-1]-v[..., :-2, 1:-1]))


def audit(sequence):
    torch.testing.assert_close(reflect(reflect(sequence)), sequence, atol=0, rtol=0)
    expected = divergence(sequence).flip(-2)
    torch.testing.assert_close(divergence(reflect(sequence)), expected, atol=0, rtol=0)
    torch.testing.assert_close(reflect(sequence.diff(dim=2)), reflect(sequence).diff(dim=2), atol=0, rtol=0)


def features(normal, mirrored, truth):
    error = truth-normal
    other = truth-mirrored
    combined = .5*(error+other)
    asymmetry = .5*(error-other)
    waveform = error-error.mean(2, keepdim=True)
    mirror_waveform = other-other.mean(2, keepdim=True)

    def energy(x):
        return x.square().mean(DIM)

    def cosine(x, y):
        return (x*y).mean(DIM)/(energy(x)*energy(y)).sqrt().clamp_min(1.e-16)

    first, second, mean, shape = [energy(x) for x in (error, other, combined, asymmetry)]
    torch.testing.assert_close(.5*(first+second), mean+shape, atol=1.e-9, rtol=1.e-6)
    return torch.stack((first, second, mean, 4*shape, cosine(error, other),
                        energy(waveform), energy(mirror_waveform), cosine(waveform, mirror_waveform),
                        cosine(error.diff(dim=2), other.diff(dim=2))), dim=1)


@torch.inference_mode()
def run(native, reference, episodes, role, seed):
    selected = keys(episodes, role, seed)
    if role=="fit":
        selected = selected[::2]
    rows = []
    with Trajectory(native) as trace:
        for batch in groups(selected, BATCH):
            truth = episodes.load(batch, 200)
            prefix = truth[:, :, :FRAMES].contiguous()
            audit(prefix)
            h = prefix
            ctx = reference.prepare(prefix)
            mirror_ctx = reference.prepare(reflect(prefix))
            for t in range(0, max(PULSES)+FRAMES, FRAMES):
                released, raw = trace.issue(reference, ctx, h, t)
                if t in PULSES:
                    reflected, reflected_raw = trace.issue(reference, mirror_ctx, reflect(h), t)
                    target = truth[:, :, t+FRAMES:t+2*FRAMES]
                    for which, regular, alternative in (("native", raw, reflected_raw),
                                                         ("corrected", released, reflected)):
                        report = features(regular, reflect(alternative), target)
                        for case, row in zip(batch, report.tolist()):
                            rows.append(dict(seed=seed, role=role, file=case["file"], origin=case["start"],
                                             condition=case["re"], t=t, stage=which,
                                             **dict(zip(("normal_mse", "reflected_mse", "midpoint_mse", "native_disagreement",
                                                         "error_cosine", "normal_wave_energy", "reflected_wave_energy",
                                                         "wave_cosine", "temporal_gradient_cosine"), row))))
                h = released
        assert trace.calls == len(selected)*4*(1+max(PULSES)//FRAMES+len(PULSES))
    return pd.DataFrame(rows), dict(cases=len(selected), sample_denoiser_calls=trace.calls)


def summarize(table):
    out = []
    for (role, stage), group in table.groupby(["role", "stage"]):
        for scope, rows in [("all", group), *group.groupby("t")]:
            avg = rows.groupby(["condition", "file"]).mean(numeric_only=True)
            for arm in ("reflected", "midpoint"):
                per_file = pd.DataFrame(dict(normal=-avg.normal_mse, alternative=-avg[f"{arm}_mse"],
                                             field_energy=avg.normal_mse))
                m = avg.groupby(level=0).mean().mean()
                out.append(dict(role=role, stage=stage, scope=scope, arm=arm,
                                **gain_difference(per_file, "alternative", "normal"), error_cosine=m.error_cosine,
                                wave_cosine=m.wave_cosine, temporal_gradient_cosine=m.temporal_gradient_cosine,
                                disagreement_over_native_error=m.native_disagreement/m.normal_mse))
    return pd.DataFrame(out)


def main(seed):
    native = Native()
    reference, digest, _ = load(native, "independent", seed)
    result, ledger = [], {}
    for role in ("fit", "dev"):
        table, ledger[role] = run(native, reference, Episodes("dipred", role), role, seed)
        result.append(table)
    table = pd.concat(result, ignore_index=True)
    table.to_csv(R/f"{TAG}_{seed}_windows.csv.gz", index=False)
    report = summarize(table)
    report.to_csv(R/f"{TAG}_{seed}_summary.csv", index=False)
    budget = dict(seed=seed, code=sha(Path(__file__)), backbone=sha(CHECKPOINT), reference=digest,
                  windows=PULSES, transform="reflect_y_and_negate_v", **ledger)
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(budget, indent=2)+"\n")
    print(report[report.scope.eq("all")].round(6).to_string(index=False), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args().seed)
