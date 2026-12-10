"""Fit equal-energy correction directions on the registered 20-to-20 folds."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from dictionary_head import ARMS, DictionaryHead, DirectionPacket, energy, make_dictionary, predict
from episode_model import UNIT
from fit_actual_predictors import input_bundle
from fit_clock import geometry
from fit_conditioned import PREVIOUS, ROOT as CONDITIONED, STEPS, metadata, monitored_loss
from fit_episode import strategy
from fit_experts import initial, predict as expert_predict, restore as restore_expert
from fit_fine_coverage import meld
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "fits"
BASIS = CONDITIONED / "fits" / "42"
EXPERTS = CONDITIONED / "expert_fits" / "42"
COVERAGE = PREVIOUS / "coverage"


@torch.no_grad()
def packet(data, standard, meta, expert, audit=False):
    features = geometry(data, standard, meta)
    prediction, action, _ = expert_predict(expert, features, "expert_aligned")
    return DirectionPacket(features, action, make_dictionary(data, audit=audit)), prediction


def batches(bank, archive, fold, coverage, basis, experts, held=True):
    a, b, panels, match, _, cutoff, *_ = bank.fold(fold)
    base, proxy = strategy("measured", fold, 42, cutoff)
    heads = [load(path / str(fold) / "pair_mse", 960) for path in (NATIVE_FITS, HISTORY_FITS)]
    coeff = coefficients(fold)
    n = len(a.data["rows"])
    ids = matched_ids(match, n)
    i, j = ids["measured"], [k - n for k in ids["numerical"]]
    data = meld(input_bundle(a, i, archive, base, proxy, heads, coeff, fold),
                input_bundle(b, j, archive, base, proxy, heads, coeff))
    y = torch.cat((a.data["y"][i], b.data["y"][j]))
    meta = pd.concat((metadata(a, i, "measured"), metadata(b, j, "numerical")), ignore_index=True)
    scale_path = BASIS / f"stats_{fold}.json"
    assert sha_file(scale_path) == basis["products"][scale_path.name]
    stats = read_json(scale_path)
    standard = tuple(data.past.new_tensor(stats[k]) for k in ("center", "scale"))
    expert_path = EXPERTS / str(fold) / "expert_aligned"
    assert sha_file(expert_path / "receipt.json") == experts["fits"][f"{fold}/expert_aligned"]
    expert = restore_expert(expert_path, 480, initial(fold))
    training, _ = packet(data, standard, meta, expert, audit=True)
    order = COVERAGE / f"order_{fold}.json"
    assert sha_file(order) == coverage["products"][order.name]
    local = {key: index for index, key in enumerate(ids["mixed"])}
    schedule = [[local[k] for k in batch] for batch in read_json(order)["mixed"]]
    evaluation = []
    if held:
        seen = set(tensor_keys(a.data["x"][i]) + tensor_keys(b.data["x"][j]))
        for panel in panels:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            legal = input_bundle(panel, slice(None), archive, base, proxy, heads, coeff)
            medium = "measured" if panel.scope.startswith("measured") else "numerical"
            item, issued = packet(legal, standard, metadata(panel, slice(None), medium), expert)
            evaluation.append((panel, item, issued))
    return training, y, schedule, evaluation


def fit(path, item, y, schedule, held, arm, seed, identity):
    if path and (path / "receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = DictionaryHead().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    traces, validation = [], []
    start = perf_counter()
    for step, ids in enumerate(schedule, 1):
        i = torch.as_tensor(ids, device=y.device)
        point, action, state = model(item, i, arm)
        loss = monitored_loss(point, y[i])
        opt.zero_grad(set_to_none=True)
        (loss[0] / UNIT**2).backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), .8)
        internal = torch.stack([p.grad.norm() for p in model.query.parameters()]).norm()
        final = model.weights.weight.grad.norm()
        anchor = item.action[i]
        drift = (energy(action) - energy(anchor)).abs().amax()
        if step == 1:
            assert torch.equal(action, anchor) and final > 0, (arm, final.item())
        if step == 2:
            assert internal > 0, arm
        opt.step()
        items = (*loss, action.square().mean(), (action-anchor).square().mean(),
                 state.var(unbiased=False), grad, internal, final, drift)
        traces.append([step, perf_counter()-start, *torch.stack(items).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if path and (step % 48 == 0 or step in STEPS):
            for panel, inputs, _ in held:
                out = predict(model, inputs, arm)[0]
                e = (out - panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                m = pd.DataFrame(e).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step, panel.scope, m.mean(), m.iloc[0], m.iloc[:5].mean(), m.iloc[-5:].mean()])
    frame = pd.DataFrame(traces, columns=("step", "seconds", "mse", "first", "early5", "late5",
                                        "action_energy", "displacement_energy", "state_variance",
                                        "gradient", "query_grad", "head_grad", "max_patch_energy_drift"))
    assert np.isfinite(frame.to_numpy()).all()
    if arm != "amplitude_only":
        assert frame.max_patch_energy_drift.max() < 2e-7
    if path:
        frame.to_csv(path / "train.csv", index=False)
        pd.DataFrame(validation, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
            path / "validation.csv", index=False)
        save_receipt(path, "receipt.json", definition=identity, arm=arm, seed=seed, updates=len(schedule),
                     examples=sum(len(i) for i in schedule), distinct_windows=len(item),
                     parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0, new_confirmation_opened=0)
    else:
        print(f"{arm}: exact issued initialization and live output/query gradients, "
              f"max patch drift {frame.max_patch_energy_drift.max():.3g}", flush=True)


def restore(path, step):
    file = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][file.name] == sha_file(file)
    model = DictionaryHead().cuda().eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model


def run(seed, smoke, arms):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    output = OUTPUT / str(seed)
    definition = output / "definition.json"
    names = ("PROTOCOL.md", "dictionary_head.py", "fit_dictionary.py")
    identity = dict(source=bank.provenance, native=sha_file(RECORD / "receipt.json"), seed=seed,
                    arms=list(arms), code={name: sha_file(ROOT / name) for name in names},
                    coverage=sha_file(COVERAGE / "receipt.json"), experts=sha_file(EXPERTS / "receipt.json"),
                    standard=sha_file(BASIS / "receipt.json"), steps=list(STEPS))
    if not smoke:
        output.mkdir(parents=True, exist_ok=True)
        if not definition.exists():
            write(definition, identity)
        assert read_json(definition) == identity
    raw, utility, fits = [], [], {}
    for fold in range(len(FOLDS)):
        train, y, schedule, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        if smoke:
            for arm in arms:
                fit(None, train, y, schedule[:5], [], arm, seed, None)
            return
        for panel, inputs, issued in held:
            v = inputs.base.fine.data.centers[:, 0]
            for name, values in (("frozen", v), ("issued", issued)):
                records(raw, panel, fold, name, 0, seed, values.cpu())
            signed_rows(utility, panel, "issued", "source_inverse", fold, seed, 0,
                        issued.cpu(), inputs.action.cpu())
        for arm in arms:
            loc = output / str(fold) / arm
            fit(loc, train, y, schedule, held, arm, seed, sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(loc / "receipt.json")
            for step in STEPS:
                model = restore(loc, step)
                for panel, inputs, _ in held:
                    point, action = predict(model, inputs, arm)
                    records(raw, panel, fold, arm, step, seed, point.cpu())
                    if step == STEPS[-1]:
                        signed_rows(utility, panel, arm, "source_inverse", fold, seed, step,
                                    point.cpu(), action.cpu())
            print(f"seed {seed} fold {fold} {arm} complete", flush=True)
    frame = with_columns(pd.DataFrame(raw))
    key = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not frame.duplicated(key + ["lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
    frame.to_csv(output / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(utility).to_csv(output / "signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(output, "receipt.json", definition=sha_file(definition), updates=480*len(fits), fits=fits,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.smoke, args.arms)
