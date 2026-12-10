"""Check whether source-original risk variation explains failed directional transfer."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from expert_risk import context, field_map
from fit_episode import strategy
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import ROOT as PARENT, HISTORY_FITS, NATIVE_FITS, ORDER, by_rate, forecasts, geometry_source
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_projected_support import ROOT as PROJECTION, ProjectedReadout, predict, project, rebase, restore
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = PARENT / "robust_originals"
ARMS = ("relative_mean", "relative_risk_spread")
STEPS = (240, 480)
PENALTY = 8.


def plans(meta, order):
    table = []
    for ix in order:
        files = pd.factorize(meta.file.iloc[ix])[0]
        bins = [np.flatnonzero(files == k).tolist() for k in sorted(set(files))]
        assert len(bins) > 1
        assert set(j for bin in bins for j in bin) == set(range(len(ix)))
        table.append(bins)
    return table


def train(out, source, y, order, file_plans, arm, identity):
    if (out / "receipt.json").exists():
        assert verify(out)["definition"] == identity
        return
    out.mkdir(exist_ok=True, parents=True)
    x = project(source, "signed_projection")
    baseline = (source.anchor - y).square().mean((1, 2, 3, 4))
    torch.manual_seed(42)
    net = ProjectedReadout().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    start = perf_counter()
    rows = []
    for step, (ix, groups) in enumerate(zip(order, file_plans), 1):
        weight, latent = net(x[ix], source.weight[ix])
        change = field_map(weight - source.weight[ix]) * source.direction[ix]
        point = source.anchor[ix] + change
        error = (point - y[ix]).square()
        risk = error.mean((1, 2, 3, 4))
        fixed = baseline[ix]
        excess = torch.stack([
            (risk[k] - fixed[k]).mean() / fixed[k].mean().clamp_min(1e-4) for k in groups
        ])
        variance = excess.var(unbiased=False)
        adjustment = PENALTY * variance if arm == "relative_risk_spread" else variance * 0
        objective = excess.mean() + adjustment
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        inner = net.net[0].weight.grad.norm()
        if step == 1:
            assert torch.equal(point, source.anchor[ix]) and net.head.weight.grad.norm() > 0
        if step == 2:
            assert inner > 0
        opt.step()
        numbers = (risk.mean(), error[:, :, 0].mean(), error[:, :, :5].mean(), error[:, :, -5:].mean(),
                   objective, excess.mean(), variance, adjustment, excess.max(), change.square().mean(),
                   latent.var(), inner, norm)
        rows.append([step, perf_counter() - start, len(groups), *torch.stack(numbers).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), out / f"step{step}.pt")
    table = pd.DataFrame(rows, columns=("step", "seconds", "originals", "mse", "first", "early5", "late5",
                                        "objective", "mean_relative", "relative_variance", "penalty", "worst_original",
                                        "energy", "state_variance", "input_gradient", "gradient"))
    assert np.isfinite(table.to_numpy()).all()
    table.to_csv(out / "train.csv", index=False)
    save_receipt(out, "receipt.json", definition=identity, arm=arm, updates=len(order),
                 parameters=sum(p.numel() for p in net.parameters()), new_native_denoises=0, new_confirmation_opened=0)


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    root = ROOT / "42_480"
    root.mkdir(exist_ok=True, parents=True)
    definition = root / "definition.json"
    ready = PROJECTION / "42_480" / "receipt.json"
    docs = ("ROBUST_ORIGINALS.md", "fit_robust_originals.py", "fit_projected_support.py", "fit_joint_risk.py")
    identity = dict(source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                    projected=sha_file(ready), order=sha_file(ORDER / "receipt.json"),
                    code={k: sha_file(PARENT / k) for k in docs}, arms=list(ARMS), penalty=PENALTY)
    if not definition.is_file():
        write(definition, identity)
    assert read_json(definition) == identity
    rows, fitted = [], {}
    for fold in range(len(FOLDS)):
        a, _, targets, matching, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        models = [load(k / str(fold) / "pair_mse", 960) for k in (NATIVE_FITS, HISTORY_FITS)]
        s, y, w, prior, inverse, selected = geometry_source(fold, models, archive, base, proxy, a, matching)
        roster = a.data["rows"].iloc[selected]
        source = rebase(s, by_rate(roster, inverse))
        order = read_json(ORDER / str(fold) / "direct_moment" / "order.json")
        groups = plans(roster, order)
        seen = set(tensor_keys(a.data["x"][selected]))
        held = []
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            z, m, d = forecasts(p, slice(None), archive, base, proxy, models)
            meta = p.data["rows"]
            case = context(z, m, d, by_rate(meta, w).clamp(0, 1), by_rate(meta, prior))
            x = rebase(case, by_rate(meta, inverse))
            held.append((p, x, project(x, "signed_projection")))
            records(rows, p, fold, "source_inverse", 0, 42, x.anchor.cpu())
        for arm in ARMS:
            out = root / str(fold) / arm
            train(out, source, y, order, groups, arm, sha_file(definition))
            fitted[f"{fold}/{arm}"] = sha_file(out / "receipt.json")
            for step in STEPS:
                net = restore(out, step)
                for p, x, packed in held:
                    u, _ = predict(net, packed, x)
                    records(rows, p, fold, arm, step, 42, u.cpu())
            print(f"Fold {fold} {arm}: complete source-relative fit.", flush=True)
    q = with_columns(pd.DataFrame(rows))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not q.duplicated(key + ["lead"]).any() and q.groupby(key).lead.nunique().eq(20).all()
    q.to_csv(root / "physical_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(root, "receipt.json", definition=sha_file(definition), fits=fitted, updates=len(fitted)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
