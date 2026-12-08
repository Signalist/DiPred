"""Fit matched physical-state supervision arms without feeding targets to the predictor."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from dictionary_head import energy, normalized_fixed
from episode_model import UNIT
from fit_conditioned import monitored_loss
from fit_dictionary import BASIS, COVERAGE, EXPERTS, OUTPUT, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import ARMS, SupervisedState, issued, predict, project_state
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
SHELF = ROOT / "fits"


@torch.no_grad()
def targets(item, y):
    ids = torch.arange(len(item), device=y.device)
    residual = y-issued(item, ids)
    return tuple(torch.cat([project_state(item, i, z[i]) for i in ids.split(8)])
                 for z in (residual, residual.roll(4, dims=2)))


def competition(net, point, auxiliary):
    layers = (net.query[0].weight, net.join[0].weight)
    a = torch.autograd.grad(point, layers, retain_graph=True)
    b = torch.autograd.grad(auxiliary, layers, retain_graph=True)
    a, b = (torch.cat([v.flatten() for v in values]) for values in (a, b))
    norms = a.norm(), b.norm()
    return [float(x) for x in (*norms, (a*b).sum()/(norms[0]*norms[1]).clamp_min(1e-16))]


def fit(path, item, y, schedule, evaluation, truth, arm, seed, identity):
    if path and (path / "receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = SupervisedState().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    summary, validation, gradients = [], [], []
    start = perf_counter()
    for step, slot in enumerate(schedule, 1):
        i = torch.as_tensor(slot, device=y.device)
        point, state, action, context = model(item, i, arm)
        loss = monitored_loss(point, y[i])
        aux = (state-truth[arm == "lag_shifted_labels"][i]).square().mean()
        w = float(arm != "lag_points_only")
        if step in (1, 2, 48, 240, 480):
            gradients.append([step, *competition(model, loss[0]/UNIT**2, aux/UNIT**2)])
        opt.zero_grad(set_to_none=True)
        ((loss[0]+w*aux)/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8)
        g = [part.weight.grad.norm() for part in (model.decode[-1], model.state, model.prior, model.query[0])]
        if step == 1:
            assert torch.equal(point, issued(item, i)) and g[0] > 0
            assert bool(g[1] > 0) == bool(w)
        if step == 2:
            assert min(g) > 0, (arm, [float(x) for x in g])
        opt.step()
        drift = (energy(action)-energy(item.action[i])).abs().amax()
        terms = (*loss, aux, aux*w, state.var(), context.var(), action.square().mean(),
                 (action-item.action[i]).square().mean(), drift, norm, *g)
        summary.append([step, perf_counter()-start, *torch.stack(terms).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, pack, reference in evaluation:
                p, z, _ = predict(model, pack, arm)
                y_hold = panel.data["y"]
                physical = (p-y_hold).square().mean((1, 3, 4))
                target = targets(pack, y_hold)[0]
                diagnostic = (target-z).square().mean((1, 3, 4))
                file = panel.data["rows"].file.to_numpy()
                m, s = (pd.DataFrame(a.cpu().numpy()).groupby(file).mean().mean() for a in (physical, diagnostic))
                validation.append([step, panel.scope, m.mean(), m.iloc[1:].mean(), m.iloc[0], m.iloc[:5].mean(),
                                   m.iloc[-5:].mean(), s.mean()])
    frame = pd.DataFrame(summary, columns=("step", "seconds", "mse", "first", "early5", "late5", "state_mse",
                                          "weighted_state_loss", "state_variance", "decoder_state_variance",
                                          "action_energy", "rotation_energy", "energy_drift", "gradient",
                                          "readout_grad", "state_grad", "prior_grad", "query_grad"))
    assert np.isfinite(frame).all().all() and frame.energy_drift.max() < 2e-7
    if path:
        frame.to_csv(path / "train.csv", index=False)
        pd.DataFrame(gradients, columns=("step", "physical", "state", "cosine")).to_csv(
            path / "gradient_alignment.csv", index=False)
        pd.DataFrame(validation, columns=("step", "scope", "mse", "mse_2_20", "first", "early5", "late5",
                                          "state_mse")).to_csv(path / "validation.csv", index=False)
        save_receipt(path, "receipt.json", definition=identity, seed=seed, arm=arm, updates=len(schedule),
                     examples=sum(map(len, schedule)), distinct_windows=len(item),
                     parameters=sum(p.numel() for p in model.parameters()), new_native_denoises=0,
                     new_confirmation_opened=0)
    else:
        print(f"{arm}: exact initialization, live state, initial-state and readout gradients, "
              f"maximum energy drift {frame.energy_drift.max():.3g}", flush=True)


def restore(path, step):
    file = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][file.name] == sha_file(file)
    model = SupervisedState().cuda().eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def state_rows(store, panel, fold, seed, step, arm, estimated, target):
    unit = lambda x: x.mean((1, 3, 4)).cpu().numpy().reshape(-1)
    meta = panel.data["rows"][["file", "group", "boundary", "rate"]]
    table = meta.loc[meta.index.repeat(20)].reset_index(drop=True)
    table["lead"] = np.tile(np.arange(1, 21), len(meta))
    table["target_mse"] = unit(target.square())
    table["state_error"] = unit((estimated-target).square())
    table["twice_alignment"] = unit(2*estimated*target)
    table["state_energy"] = unit(estimated.square())
    return store.append(table.assign(scope=panel.scope, fold=fold, seed=seed, checkpoint=step, arm=arm))


@torch.inference_mode()
def fixed_probe(item, state, reference, mode):
    # Frozen transport used only to measure whether the recovered direction is useful.
    ids = torch.arange(len(item), device=state.device)
    shifted = torch.cat((torch.zeros_like(state[:, :, :1]), state[:, :, :-1]), dim=2) if mode == "previous" else state
    tangent = project_state(item, ids, shifted)
    return reference + normalized_fixed(item.action+.25*tangent, item.action) - item.action


def run(seed, smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    output = SHELF / str(seed)
    definition = output / "definition.json"
    names = ("PROTOCOL.md", "fit_supervised.py", "state_model.py")
    identity = dict(source=bank.provenance, seed=seed, steps=list(STEPS), arms=list(ARMS),
                    code={name: sha_file(ROOT / name) for name in names}, cache=sha_file(RECORD / "receipt.json"),
                    reference=sha_file(EXPERTS / "receipt.json"), matched=sha_file(OUTPUT / "42" / "definition.json"))
    if not smoke:
        output.mkdir(exist_ok=True, parents=True)
        if not definition.exists():
            write(definition, identity)
        assert read_json(definition) == identity
    forecasts, states, fits = [], [], {}
    for fold in range(len(FOLDS)):
        train, y, schedule, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        source_states = targets(train, y)
        if smoke:
            for arm in ARMS:
                fit(None, train, y, schedule[:5], [], source_states, arm, seed, None)
            return
        hold_labels = [targets(item, panel.data["y"])[0] for panel, item, _ in held]
        for arm in ARMS:
            loc = output / str(fold) / arm
            fit(loc, train, y, schedule, held, source_states, arm, seed, sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(loc / "receipt.json")
            for step in STEPS:
                model = restore(loc, step)
                for (panel, item, reference), actual in zip(held, hold_labels):
                    point, state, _ = predict(model, item, arm)
                    records(forecasts, panel, fold, arm, step, seed, point.cpu())
                    state_rows(states, panel, fold, seed, step, arm, state, actual)
                    if step == STEPS[-1]:
                        for mode in ("previous", "current"):
                            result = fixed_probe(item, state, reference, mode)
                            records(forecasts, panel, fold, f"probe_{mode}_{arm}", step, seed, result.cpu())
            print(f"fold {fold} {arm} seed {seed} complete", flush=True)
    with_columns(pd.DataFrame(forecasts)).to_csv(output / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(states, ignore_index=True).to_csv(output / "state_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(output, "receipt.json", definition=sha_file(definition), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.smoke)
