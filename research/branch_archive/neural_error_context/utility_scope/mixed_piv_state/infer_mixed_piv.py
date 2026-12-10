"""Apply the mixed supervised head after one original DiPred issue per window."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_dynamic import setup
from fit_mixed_piv import ARCHITECTURES, DOSES, OUT, STEPS, subset
from fit_split_state import predict
from infer_split_state import prepare
from kinematics_data import digest
from piv_bridge import SPLITS, loaded_bridge


@torch.inference_mode()
def apply(features, architecture, dose, step=1440, seed=42, fold="deployment"):
    path = OUT / str(seed) / str(fold) / dose / architecture / f"step{step}.pt"
    torch.cuda.synchronize()
    start = perf_counter()
    prediction, delta, latent = predict(features, architecture, path)
    torch.cuda.synchronize()
    return dict(forecast=prediction.cpu(), frozen_split=features.centre.cpu(), increment=delta.cpu(),
                state_rms=latent.square().mean((1, 3, 4)).sqrt().cpu(), architecture=architecture,
                dose=dose, step=step, seed=seed, checkpoint=digest(path), readout_seconds=perf_counter()-start)


def cache_smoke(output):
    fold, seed, step = 3, 42, 1440
    panel = "measured_expanded"
    r, features, y, _, stamp = loaded_bridge(fold)
    i = int(r.index[r.panel.eq(panel) & r.group.isin(SPLITS[fold]) & r.rate.eq(2)][0])
    p = subset(features, [i])
    key = r.iloc[i].input_sha256
    previous = pd.read_csv(OUT / str(seed) / str(fold) / panel / "physical_leads.csv.gz")
    report = {}
    for arm in ARCHITECTURES:
        pred = apply(p, arm, "full", step, seed, fold)
        expected = previous[(previous.input_sha256 == key) & (previous.checkpoint == step)
                            & (previous.arm == "full_"+arm)].sort_values("lead")
        assert expected.lead.tolist() == list(range(1, 21))
        mse = (pred["forecast"]-y[i:i+1].cpu()).square().mean((0, 1, 3, 4)).numpy()
        np.testing.assert_allclose(mse, expected.mse, atol=3e-9, rtol=1e-5)
        report[arm] = dict(checkpoint=pred["checkpoint"],
                           max_lead_mse_difference=float(np.abs(mse-expected.mse).max()))
    write(output, dict(input_sha256=key, frozen_measured_cache=stamp, forms=report, verify_scope=panel,
                       code=digest(Path(__file__)), held_fold=fold, truth_used_in_readout=False,
                       new_native_denoises=0, new_confirmation_opened=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--rate", choices=(1, 2), type=int, default=1)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="one_native")
    parser.add_argument("--dose", choices=DOSES, default="full")
    parser.add_argument("--step", choices=STEPS, type=int, default=1440)
    parser.add_argument("--cache-smoke", type=Path)
    a = parser.parse_args()
    setup()
    if a.cache_smoke:
        cache_smoke(a.cache_smoke)
    elif a.observed is None or a.output is None:
        parser.error("Supply observation and output paths or --cache-smoke.")
    else:
        obs = torch.load(a.observed, map_location="cpu", weights_only=True)
        features, receipt = prepare(obs, a.rate, False)
        with a.output.open("xb") as dest:
            torch.save(dict(**apply(features, a.architecture, a.dose, a.step), **receipt), dest)
