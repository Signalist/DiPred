"""Train matched coordinate averages on one frozen backbone issuance."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import DUAL_RUN, HISTORY_FITS, NATIVE_FITS, ORDER
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import DEPENDENCY, ROOT as PARENT, coefficients, get_bundle, restore
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from residual_coordinates import CoordinateCorrector, laboratory, perpendicular
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = PARENT / "frame_average"
ARMS = ("observed_orbit", "world_orbit", "shifted_orbit", "motion_orbit")
STEPS = (240, 480)


def actual_axes(data, name):
    u = data.obs_axis
    if name == "world_orbit":
        u = laboratory(u)
    elif name == "shifted_orbit":
        u = u.roll(4, dims=-1)
    v = perpendicular(u)
    return (u, v, -u, -v)


def select(data, ix, arm):
    causes = "observed_motion" if arm == "motion_orbit" else "observed_coords"
    x = [replace(data, obs_axis=axis).select(ix, causes) for axis in actual_axes(data, arm)]
    return [torch.cat(y) for y in zip(*x)]


def forward(net, data, ix, arm):
    x, state = net(*select(data, ix, arm))
    parts = x.unflatten(0, (4, len(ix)))
    return parts.mean(0), parts, state


@torch.inference_mode()
def inference(net, data, name):
    parts = [forward(net, data, k, name)[:2] for k in torch.arange(len(data)).split(8)]
    return torch.cat([x[0] for x in parts]), torch.cat([x[1] for x in parts], dim=1)


def fit(path, source, y, order, held, name, definition):
    if (path / "receipt.json").exists():
        assert verify(path)["definition"] == definition
        return
    path.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    net = CoordinateCorrector().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    start = perf_counter()
    trace, validation = [], []
    for i, ix in enumerate(order, 1):
        d, family, state = forward(net, source, ix, name)
        issued = source.anchor[ix] + d
        score = (issued - y[ix]).square()
        opt.zero_grad(set_to_none=True)
        (score.mean() / UNIT ** 2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        stem, context, decoder = [x.weight.grad.norm() for x in (net.visible[0], net.support[0], net.readout)]
        if i == 1:
            assert torch.equal(issued, source.anchor[ix]) and decoder > 0
        if i == 2:
            assert min(stem, context) > 0
        opt.step()
        stats = (score.mean(), score[:, :, 0].mean(), score[:, :, :5].mean(), score[:, :, -5:].mean(),
                 d.square().mean(), (family-d.unsqueeze(0)).square().mean(), state.var(), norm, stem, context, decoder)
        trace.append([i, perf_counter()-start, *torch.stack(stats).detach().cpu().tolist()])
        if i in STEPS:
            torch.save(net.state_dict(), path / f"step{i}.pt")
            for p, x in held:
                issued = x.anchor + inference(net, x, name)[0]
                r = (issued - p.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                leads = pd.DataFrame(r).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                validation.append([i, p.scope, leads.mean(), leads.iloc[0], leads.iloc[:5].mean(), leads.iloc[-5:].mean()])
    tr = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5", "increment_energy",
                                     "frame_disagreement", "state_variance", "gradient", "query_grad",
                                     "outcome_grad", "decoder_grad"))
    assert np.isfinite(tr.to_numpy()).all()
    tr.to_csv(path / "train.csv", index=False)
    pd.DataFrame(validation, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
        path / "validation.csv", index=False
    )
    save_receipt(path, "receipt.json", definition=definition, arm=name, updates=len(order), readouts_per_sample=4,
                 parameters=sum(v.numel() for v in net.parameters()), new_native_denoises=0,
                 new_confirmation_opened=0)


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    result = ROOT / "42_480"
    result.mkdir(exist_ok=True, parents=True)
    registration = result / "definition.json"
    docs = ("fit_frame_average.py", "FRAME_AVERAGE.md", "fit_residual_coordinates.py", "residual_coordinates.py")
    ident = dict(source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                 code={k: sha_file(PARENT / k) for k in docs},
                 references={str(k.relative_to(PARENT.parent)): sha_file(k / "receipt.json")
                             for k in (ORDER, DEPENDENCY, DUAL_RUN, NATIVE_FITS, HISTORY_FITS)},
                 arms=list(ARMS), budget=480, primary_seed=42)
    if not registration.exists():
        write(registration, ident)
    assert read_json(registration) == ident
    rows, actions, energy, proofs = [], [], [], {}
    for fold in range(len(FOLDS)):
        train, _, targets, matching, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        models = tuple(load(p / str(fold) / "pair_mse", 960) for p in (NATIVE_FITS, HISTORY_FITS))
        ads, _ = coefficients(fold)
        take = matched_ids(matching, len(train.data["rows"]))["measured"]
        x = get_bundle(train, take, archive, base, proxy, models, ads, fold)
        y = train.data["y"][take]
        schedule = read_json(ORDER / str(fold) / "direct_moment" / "order.json")
        assert len(schedule) == STEPS[-1]
        held = []
        seen = set(tensor_keys(train.data["x"][take]))
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            h = get_bundle(p, slice(None), archive, base, proxy, models, ads)
            held.append((p, h))
            records(rows, p, fold, "source_inverse", 0, 42, h.anchor.cpu())
        for name in ARMS:
            path = result / str(fold) / name
            fit(path, x, y, schedule, held, name, sha_file(registration))
            proofs[f"{fold}/{name}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                net = restore(path, step)
                for p, h in held:
                    d, members = inference(net, h, name)
                    u = h.anchor + d
                    records(rows, p, fold, name, step, 42, u.cpu())
                    if step == STEPS[-1]:
                        signed_rows(actions, p, name, "source_inverse", fold, 42, step, u.cpu(), d.cpu())
                        stats = (members-d.unsqueeze(0)).square().mean((0, 2, 3, 4, 5)).tolist()
                        meta = p.data["rows"][["file", "group", "boundary", "rate"]].to_dict("records")
                        energy.extend(dict(**v, arm=name, scope=p.scope, fold=fold, disagreement=k)
                                      for v, k in zip(meta, stats))
            print(f"Fold {fold} {name}: finished averaging four frames.", flush=True)
    leads = with_columns(pd.DataFrame(rows))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not leads.duplicated(key+["lead"]).any() and leads.groupby(key).lead.nunique().eq(20).all()
    leads.to_csv(result / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(actions).to_csv(result / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(energy).to_csv(result / "frame_disagreement.csv", index=False)
    save_receipt(result, "receipt.json", definition=sha_file(registration), fits=proofs, updates=len(proofs)*480,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
