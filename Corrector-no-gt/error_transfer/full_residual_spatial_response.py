"""Separate previous-window error by spatial wavelength before passing it through the frozen DiPred."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import linearized, wave
from .full_residual_state_age import predict
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


BANDS = ("at_least_16", "8_to_16", "4_to_8", "below_4")
WINDOWS = (2, 5)
DIMS = (1, 2, 3, 4)


def cosine_basis(length, device):
    k = torch.arange(length, device=device, dtype=torch.float64)[:, None]
    x = k.T + .5
    basis = torch.cos(torch.pi * k * x / length) * (2 / length) ** .5
    basis[0] *= .5 ** .5
    return basis


class SpatialBands:
    """Orthogonal 2-D cosine modes, with even extension at the edge of the measured field."""

    def __init__(self, height, width, device):
        self.y = cosine_basis(height, device)
        self.x = cosine_basis(width, device)
        ky = torch.arange(height, device=device, dtype=torch.float64)[:, None] / (2 * height)
        kx = torch.arange(width, device=device, dtype=torch.float64)[None, :] / (2 * width)
        frequency = torch.sqrt(ky.square() + kx.square())
        # Modes exactly at a threshold belong to the longer-wavelength band.
        self.masks = torch.stack((frequency <= 1/16, (frequency > 1/16) & (frequency <= 1/8),
                                  (frequency > 1/8) & (frequency <= 1/4), frequency > 1/4))
        assert self.masks.sum(0).eq(1).all()

    def split(self, field):
        coeffs = self.y @ field.double() @ self.x.T
        parts = [(self.y.T @ (coeffs * mask) @ self.x).to(field.dtype) for mask in self.masks]
        torch.testing.assert_close(sum(parts), field, rtol=4e-6, atol=1e-7)
        return dict(zip(BANDS, parts))


def load_readouts():
    weights = {}
    for seed in (42, 7):
        with np.load(ROOT / "weights" / f"full_residual_tangent_context_{seed}.npz") as archive:
            for t in (20, 80):
                for fold in range(6):
                    weights[seed, t, fold] = torch.as_tensor(archive[f"t{t}_fold{fold}_native"].T,
                                                             device="cuda", dtype=torch.float64)
    return weights


def per_case_inner(a, b):
    return (a.double() * b.double()).mean(DIMS)


@torch.inference_mode()
def measure(ds, role, weights, filter_weights, regimes, held, model, draw):
    sampler = SingleDiffusion(draw.native)
    split = SpatialBands(32, 64, "cuda")
    cases = ds.cases(200, "fit" if role == "held" else "dev")
    if role == "held":
        cases = [row for row in cases if row["re"] in held]
    rows = []
    for batch in groups(cases, 4 if role == "held" else 2):
        assert len({row["file"] for row in batch}) == 1
        fold = regimes.index(batch[0]["re"]) % 5 if role == "held" else 5
        seq = ds.load(batch, 100)
        initial = seq[:, :, :20].contiguous()
        snapshots = []

        def record(t, h, p):
            last = snapshots[-1][2] if snapshots else initial
            assert torch.equal(last, h)
            snapshots.append((h, draw.field, p))

        if role == "held":
            predict_without_source_donors(model, initial, 5, batch, record)
        else:
            model(initial, 100, observe=record)
        for window in WINDOWS:
            t = 20 * (window - 1)
            history, raw, issued = snapshots[window - 1]
            error = (seq[:, :, t+20:t+40] - issued).double()
            parent = wave(seq[:, :, t+10:t+20] - history[:, :, 10:])
            legal = predict(initial, filter_weights[t-10]) - wave(history[:, :, 10:])
            # Prefix-based filter predicts a centered wave but remove tiny solver roundoff.
            legal = wave(legal)
            actual_parts = split.split(parent)
            input_power = per_case_inner(parent, parent)
            current = torch.cat([wave(z).flatten(1, 2) for z in (issued, raw)], 1).flatten(2).double()

            def propagate(part):
                direction = torch.cat((torch.zeros_like(part), part), 2)
                primal, tangent = linearized(sampler.draw, history, direction)
                torch.testing.assert_close(primal, raw, atol=5e-6, rtol=0)
                return wave(tangent).flatten(1, 2).flatten(2).double()

            actual_full = propagate(parent)
            all_parts = {"measured": actual_parts, "initial_filter": split.split(legal)}
            for name, parts in all_parts.items():
                tangents = {band: propagate(field) for band, field in parts.items()}
                summed = sum(tangents.values())
                if name == "measured":
                    torch.testing.assert_close(summed, actual_full, rtol=.0003, atol=3e-6)
                tangents["all"] = summed
                for seed in (42, 7):
                    w = weights[seed, t, fold]
                    base = (w[:, :80] @ current).reshape_as(error)
                    target = error - base
                    full = (w[:, 80:] @ summed).reshape_as(error)
                    for band, tangent in tangents.items():
                        pred = (w[:, 80:] @ tangent).reshape_as(error)
                        kept = target - pred
                        dropped = target - (full - pred)
                        piece = parts[band] if band != "all" else sum(parts.values())
                        truth = actual_parts[band] if band != "all" else parent
                        values = dict(mse=per_case_inner(error, error), base_mse=per_case_inner(target, target),
                                      keep_mse=per_case_inner(kept, kept), drop_mse=per_case_inner(dropped, dropped),
                                      parent_power=input_power, true_part=per_case_inner(truth, truth),
                                      estimate_part=per_case_inner(piece, piece), part_dot=per_case_inner(piece, truth),
                                      child_dot=per_case_inner(target, pred), child_power=per_case_inner(pred, pred))
                        for case, v in zip(batch, torch.stack(list(values.values()), 1).tolist()):
                            rows.append(dict(role=role, seed=seed, window=window, driver=name, band=band,
                                             file=case["file"], origin=case["start"], condition=case["re"],
                                             **dict(zip(values, v))))
    return pd.DataFrame(rows)


def summarize(records):
    keys = ["role", "seed", "window", "driver", "band"]
    cols = list(records.columns[records.columns.get_loc("mse"):])
    by_re = records.groupby(keys + ["condition", "file"])[cols].mean().groupby(keys + ["condition"]).mean()
    equal = by_re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition", append=True)
    table = pd.concat((by_re, equal)).reset_index()
    table["base_gain_pct"] = 100 * (1 - table.base_mse/table.mse)
    table["keep_gain_pct"] = 100 * (1 - table.keep_mse/table.mse)
    table["drop_gain_pct"] = 100 * (1 - table.drop_mse/table.mse)
    table["parent_share_pct"] = 100 * table.true_part / table.parent_power
    table["state_cosine"] = table.part_dot / np.sqrt(table.true_part * table.estimate_part).clip(lower=1e-20)
    return table


if __name__ == "__main__":
    configure("cuda")
    source = Episodes("dipred", "fit")
    regimes = sorted({row["re"] for row in source.rows})
    with np.load(ROOT / "weights/full_residual_state_age.npz") as archive:
        filters = {int(g): torch.as_tensor(w, dtype=torch.float32, device="cuda")
                   for g,w in zip(archive["gaps"], archive["coefficients"])}
        held = archive["held_Re"].tolist()
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    readouts = load_readouts()
    records = []
    for ds, role in ((source, "held"), (Episodes("dipred", "dev"), "dev")):
        records.append(measure(ds, role, readouts, filters, regimes, held, model, draw))
        print("finished", role, flush=True)
    records = pd.concat(records, ignore_index=True)
    path = ROOT / "results"
    records.to_csv(path / "full_residual_spatial_response_records.csv.gz", index=False)
    table = summarize(records)
    table.to_csv(path / "full_residual_spatial_response_summary.csv", index=False)
    print(table.query('condition=="equal_Re" and seed==42').pivot_table(
        index=["role","window","driver"], columns="band", values="keep_gain_pct").round(3))
