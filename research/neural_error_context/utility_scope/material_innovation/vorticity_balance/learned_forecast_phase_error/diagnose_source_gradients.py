"""Test whether mixed-source gradients agree on the learned phase head."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from episode_model import UNIT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from fit_phase_error import OUT as FITS, ROOT, load
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive
from phase_direction_model import prepare
from ridge_data import FOLDS
from state_model import issued
from train_prefix import configure

OUT = ROOT/"source_derivatives"
DRAW_STEPS = (0, 8, 16, 24, 40, 56, 72, 96, 120, 144, 192, 224, 256, 304, 352, 416)


def gradient(net, inputs, y, ids):
    point = net(inputs, ids, "phase_paired")[0]
    loss = (point-y[ids]).square().mean()
    head = net.decode[-1].weight
    hidden = net.query[0].weight
    final, prior = torch.autograd.grad(loss/UNIT**2, (head, hidden))
    left, right = final.clone().chunk(2, dim=0)
    return dict(phase=right.flatten(), free=left.flatten(), query=prior.flatten()), loss.item()


def compare():
    OUT.mkdir(exist_ok=True)
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, expert, aux = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    fit = FITS/"42"
    weights = verify(fit)
    raw = []
    for fold in range(len(FOLDS)):
        packet, y, plan, _ = batches(bank, archive, fold, coverage, basis, expert, held=False)
        p = issued(packet, torch.arange(len(y), device=y.device))
        x, meta = training_metadata(bank, fold)
        prepared = prepare(packet, p, x, auxiliary(fold, aux))
        medium = torch.as_tensor(meta.medium.eq("measured").to_numpy(), device=y.device)
        path = fit/str(fold)/"phase_paired"
        assert sha_file(path/"receipt.json") == weights["fits"][f"{fold}/phase_paired"]
        for checkpoint in (240, 480):
            net = load(path, checkpoint)
            for at in DRAW_STEPS:
                x = torch.as_tensor(plan[at], device=y.device)
                assert len(x) == 8 and medium[x].sum() == 4
                m, measured_loss = gradient(net, prepared, y, x[medium[x]])
                n, numerical_loss = gradient(net, prepared, y, x[~medium[x]])
                for kind in m:
                    u, v = m[kind], n[kind]
                    m_norm, n_norm = u.norm(), v.norm()
                    cosine = torch.dot(u, v)/(m_norm*n_norm).clamp_min(1e-14)
                    raw.append([fold, checkpoint, at+1, kind, measured_loss, numerical_loss,
                                m_norm.item(), n_norm.item(), cosine.item()])
        print(f"fold {fold} completed measured/numerical derivatives on {len(DRAW_STEPS)} source batches", flush=True)
    columns = ("fold", "checkpoint", "draw", "component", "measured_mse", "numerical_mse",
               "measured_gradient", "numerical_gradient", "cosine")
    table = pd.DataFrame(raw, columns=columns)
    assert np.isfinite(table.drop(columns="component")).all().all()
    table.to_csv(OUT/"raw.csv", index=False)
    summary = table.assign(
        conflict=table.cosine.lt(0),
        numerical_to_measured=table.numerical_gradient/table.measured_gradient,
    ).groupby(["checkpoint", "component"], as_index=False).agg(
        mean_cosine=("cosine", "mean"), fraction_conflict=("conflict", "mean"),
        median_gradient_ratio=("numerical_to_measured", "median"))
    summary.to_csv(OUT/"summary.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(Path(__file__)), fits=sha_file(fit/"receipt.json"),
                 valid_source_batches=len(DRAW_STEPS)*len(FOLDS), measured_future_labels_training_only=True,
                 new_native_denoises=0, new_confirmation_opened=0)
    printed = table.assign(conflict=table.cosine.lt(0)).groupby(["checkpoint", "component"])[
        ["cosine", "conflict"]].mean()
    print(printed.round(5).to_string(), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    compare()
