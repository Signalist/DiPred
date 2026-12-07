"""Measure transfer alignment and energy by orthogonal spatial band of the issued corrections."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from band_geometry import lowpass
from data_band import MatchedWindows
from fit_horizon_state import save_receipt
from fit_medium_transfer import OUT as FIT, ROLES
from fit_private import load, predict
from initial_inputs import KEYS
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
MODE = "recurrent_seed"
STEPS = (480, 960)
REGIONS = {"complete": slice(None), "first": slice(0, 1), "early5": slice(0, 5), "late5": slice(15, None)}
AXES = (1, 2, 3, 4)


def pair_terms(error, delta):
    ref = error.square().mean(AXES)
    align = 2 * (error * delta).mean(AXES)
    energy = delta.square().mean(AXES)
    loss = (error-delta).square().mean(AXES)
    torch.testing.assert_close(loss, ref-align+energy, rtol=1e-5, atol=2e-9)
    return torch.stack((ref, align, energy, loss), dim=-1)


def split(value, cutoff):
    lower = lowpass(value, cutoff)
    return {"whole": value, "common": lower, "complement": value-lower}


@torch.inference_mode()
def evaluate_panel(fold, cutoff, panel, predictors, steps):
    key = panel.data["rows"][KEYS].to_dict("records")
    y = panel.data["y"].cpu()
    base = panel.base().cpu()
    r = split(y-base, cutoff)
    home = "measured" if panel.scope == "measured_original" else "numerical"
    features = panel.features()
    rows = []
    for step in steps:
        forecasts = {}
        for role in ROLES:
            d, _ = predict(predictors[(role, step)], features, MODE)
            assert not d[:, :, 0].any()
            forecasts[role] = split(d, cutoff)
        for region, leads in REGIONS.items():
            for scope, bands in forecasts.items():
                whole = None
                for band_name, band in bands.items():
                    for component in ("all", "demeaned"):
                        e, d, control = (x[:, :, leads] for x in (r[band_name], band, forecasts[home][band_name]))
                        if component == "demeaned":
                            if region == "first":
                                continue
                            e, d, control = (x-x.mean(dim=2, keepdim=True) for x in (e, d, control))
                        actual = pair_terms(e, d)
                        if component == "all":
                            if band_name == "whole":
                                whole = actual
                            else:
                                whole = whole-actual
                        weight = (control.square().mean(AXES).sqrt() / d.square().mean(AXES).sqrt().clamp_min(1e-10))
                        equal = pair_terms(e, d * weight.view(-1, 1, 1, 1, 1))
                        values = torch.cat((actual, equal[:, 1:]), dim=1).tolist()
                        rows.extend(dict(fold=fold, scope=panel.scope, checkpoint=step, region=region,
                                         band=band_name, component=component, role=scope, home=home, **identity,
                                         reference_mse=a, alignment=b, correction_energy=c, candidate_mse=g,
                                         equal_energy_alignment=i, equal_energy=j, equal_energy_mse=k)
                                    for identity, (a,b,c,g,i,j,k) in zip(key, values))
                assert whole.abs().max() < 2e-8, whole.abs().max()
    return pd.DataFrame(rows)


def run():
    data = MatchedWindows()
    release = FIT/"42"
    enrolled = read_json(release/"receipt.json")
    rows, spectral, distributions, thresholds = [], [], [], []
    out = ROOT/"audit"
    out.mkdir(exist_ok=True)
    for index, _ in enumerate(FOLDS):
        _, _, targets, _, _, cutoff, spectra, levels, overlap = data.fold(index)
        spectral.append(spectra)
        distributions.append(overlap)
        thresholds.append(levels)
        predictors = {}
        for role in ROLES:
            key = f"{role}/{index}/{MODE}"
            p = release/key
            assert sha_file(p/"receipt.json") == enrolled["fits"][key]
            for step in STEPS:
                predictors[(role,step)] = load(p,step)
        print("source-selected band", index, cutoff, flush=True)
        for panel in targets:
            rows.append(evaluate_panel(index, cutoff, panel, predictors, STEPS))
            print("frozen band audit", index, panel.scope, flush=True)

    raw = pd.concat(rows, ignore_index=True)
    measures = ["reference_mse", "alignment", "correction_energy", "candidate_mse",
                "equal_energy_alignment", "equal_energy", "equal_energy_mse"]
    keys = ["scope", "checkpoint", "region", "band", "component", "role", "home", "rate"]
    stats = raw.groupby(keys+["file"])[measures].mean().groupby(level=keys).mean().reset_index()
    stats["net_pct"] = 100*(1-stats.candidate_mse/stats.reference_mse)
    stats["equal_energy_pct"] = 100*(1-stats.equal_energy_mse/stats.reference_mse)
    raw.to_csv(out/"per_window.csv.gz", index=False, compression=GZIP)
    stats.to_csv(out/"summary.csv", index=False)
    pd.concat(spectral, ignore_index=True).to_csv(out/"source_spectrum.csv.gz", index=False, compression=GZIP)
    pd.concat(thresholds, ignore_index=True).to_csv(out/"source_thresholds.csv", index=False)
    pd.concat(distributions, ignore_index=True).to_csv(out/"source_overlap.csv", index=False)
    save_receipt(out, "receipt.json", inputs=data.provenance, frozen=sha_file(release/"receipt.json"),
                 code={n:sha_file(ROOT/n) for n in ("audit_bands.py", "data_band.py", "band_geometry.py")},
                 fixed_discrete_denoises=4, new_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
