"""Read observed support in the physical direction of the issued forecast difference."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from expert_risk import context, field_map, observation_terms
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import (ROOT as PARENT, DUAL_RUN, HISTORY_FITS, NATIVE_FITS, ORDER, by_rate,
                            forecasts, geometry_source, moment_rows)
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = PARENT / "projected_support"
ARMS = ("signed_projection", "unsigned_projection", "motion_projection", "mismatched_projection")
STEPS = (240, 480)


@torch.no_grad()
def rebase(data, weight):
    expand = weight.expand_as(data.weight)
    anchor = data.anchor + field_map(expand - data.weight) * data.direction
    features = torch.cat((data.features[:, :-1], expand), dim=1)
    return replace(data, features=features, anchor=anchor, weight=expand)


@torch.no_grad()
def project(data, variant):
    stored = data.motion if variant == "motion_projection" else data.signed
    truth = stored[:, :12].sinh().unflatten(1, (2, 6))
    magnitude = truth.norm(dim=1)
    direction = coarse(data.direction / UNIT) / data.energy.sqrt().clamp_min(1e-5)
    perpendicular = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
    p = torch.einsum("ncthw,ncshw->nsthw", direction, truth)
    q = torch.einsum("ncthw,ncshw->nsthw", perpendicular, truth)
    angles = torch.cat((p, q), dim=1)
    if variant == "unsigned_projection":
        angles = angles.abs()
    elif variant == "mismatched_projection":
        angles = angles.abs() * torch.where(angles.roll(4, dims=-1) >= 0, 1., -1.)
    return torch.cat((data.features, angles.asinh(), magnitude.asinh().unsqueeze(2).expand_as(p)), dim=1)


class ProjectedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(36, 20, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU(),
            nn.Conv3d(20, 12, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU()
        )
        self.head = nn.Conv3d(12, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, values, weight):
        hidden = self.net(values)
        inferred = (weight + .40 * self.head(hidden).tanh()).clamp(0, 1)
        return inferred, hidden


@torch.no_grad()
def predict(net, features, data):
    weights = torch.cat([net(features[k], data.weight[k])[0] for k in torch.arange(len(data)).split(8)])
    point = data.anchor + field_map(weights - data.weight) * data.direction
    return point, weights


def fit(folder, case, y, order, hold, variant, identity):
    if (folder / "receipt.json").exists():
        assert verify(folder)["definition"] == identity
        return
    folder.mkdir(exist_ok=True, parents=True)
    x = project(case, variant)
    torch.manual_seed(42)
    net = ProjectedReadout().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    start = perf_counter()
    records_train, records_val = [], []
    for step, indices in enumerate(order, 1):
        w0 = case.weight[indices]
        chosen, state = net(x[indices], w0)
        action = field_map(chosen - w0) * case.direction[indices]
        point = case.anchor[indices] + action
        err = (point - y[indices]).square()
        opt.zero_grad(set_to_none=True)
        (err.mean() / UNIT ** 2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        inner, outer = net.net[0].weight.grad.norm(), net.head.weight.grad.norm()
        if step == 1:
            assert torch.equal(point, case.anchor[indices]) and outer > 0
        if step == 2:
            assert inner > 0
        opt.step()
        values = (err.mean(), err[:, :, 0].mean(), err[:, :, :5].mean(), err[:, :, -5:].mean(),
                  action.square().mean(), state.var(), norm, inner, outer)
        records_train.append([step, perf_counter()-start, *torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), folder / f"step{step}.pt")
            for p, d, packed in hold:
                result, _ = predict(net, packed[variant], d)
                err = (result - p.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                v = pd.DataFrame(err).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                records_val.append([step, p.scope, v.mean(), v.iloc[0], v.iloc[:5].mean(), v.iloc[-5:].mean()])
    df = pd.DataFrame(records_train, columns=("step", "seconds", "mse", "first", "early5", "late5",
                                             "action_energy", "state_variance", "gradient", "input_grad", "output_grad"))
    assert np.isfinite(df.to_numpy()).all()
    df.to_csv(folder / "train.csv", index=False)
    pd.DataFrame(records_val, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
        folder / "validation.csv", index=False
    )
    save_receipt(folder, "receipt.json", arm=variant, definition=identity, updates=len(order),
                 parameters=sum(v.numel() for v in net.parameters()), new_native_denoises=0, new_confirmation_opened=0)


def restore(out, step):
    w = out / f"step{step}.pt"
    assert sha_file(w) == read_json(out / "receipt.json")["products"][w.name]
    model = ProjectedReadout().cuda().eval()
    model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    return model


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    root = ROOT / "42_480"
    root.mkdir(exist_ok=True, parents=True)
    definition = root / "definition.json"
    docs = ("PROJECTED_SUPPORT.md", "fit_projected_support.py", "fit_joint_risk.py", "expert_risk.py")
    receipt = PARENT / "fits/42_960/receipt.json"
    identity = dict(source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                    upstream=sha_file(receipt), draws=sha_file(ORDER / "receipt.json"),
                    experts=sha_file(DUAL_RUN / "receipt.json"),
                    code={k: sha_file(PARENT / k) for k in docs}, arms=list(ARMS), steps=list(STEPS))
    if not definition.is_file():
        write(definition, identity)
    assert identity == read_json(definition)
    summary, moments, utility, proofs = [], [], [], {}
    for f in range(len(FOLDS)):
        p, _, targets, match, _, cutoff, *_ = bank.fold(f)
        base, proxy = strategy("measured", f, 42, cutoff)
        models = [load(q / str(f) / "pair_mse", 960) for q in (NATIVE_FITS, HISTORY_FITS)]
        source, y, w, var, inverse, ids = geometry_source(f, models, archive, base, proxy, p, match)
        source = rebase(source, by_rate(p.data["rows"].iloc[ids], inverse))
        observed = set(tensor_keys(p.data["x"][ids]))
        hold = []
        for case in targets:
            assert observed.isdisjoint(tensor_keys(case.data["x"]))
            z, m, direction = forecasts(case, slice(None), archive, base, proxy, models)
            meta = case.data["rows"]
            packed = context(z, m, direction, by_rate(meta, w).clamp(0, 1), by_rate(meta, var))
            actual = rebase(packed, by_rate(meta, inverse))
            visible = {k: project(actual, k) for k in ARMS}
            for k in ("unsigned_projection", "mismatched_projection"):
                torch.testing.assert_close(visible[k][:, 18:30].abs(),
                                           visible["signed_projection"][:, 18:30].abs())
            hold.append((case, actual, visible))
            records(summary, case, f, "source_inverse", 0, 42, actual.anchor.cpu())
        order = read_json(ORDER / str(f) / "direct_moment" / "order.json")
        assert len(order) == STEPS[-1]
        for arm in ARMS:
            out = root / str(f) / arm
            fit(out, source, y, order, hold, arm, sha_file(definition))
            proofs[f"{f}/{arm}"] = sha_file(out / "receipt.json")
            for step in STEPS:
                model = restore(out, step)
                for p, d, visible in hold:
                    point, w = predict(model, visible[arm], d)
                    records(summary, p, f, arm, step, 42, point.cpu())
                    if step == STEPS[-1]:
                        moments.append(moment_rows(p, d, w, d.prior, f, 42, arm, step))
                        signed_rows(utility, p, arm, "source_inverse", f, 42, step, point.cpu(),
                                    (point - d.anchor).cpu())
            print(f"Fold {f} {arm}: complete projected support test.", flush=True)
    table = with_columns(pd.DataFrame(summary))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not table.duplicated(key + ["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(root / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(moments).to_csv(root / "moment_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(utility).to_csv(root / "signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(root, "receipt.json", definition=sha_file(definition), fits=proofs, updates=len(proofs)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
