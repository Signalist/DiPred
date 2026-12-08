"""Build a causal same-verification-time residual packet within a single real window."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from fit_conditioned import metadata
from fit_dictionary import COVERAGE
from fit_horizon_state import save_receipt, verify
from fit_terminal import training_metadata
from hidden_cache import tensor_keys
from medium_matching import matched_ids
from prefix_model import PrefixVelocity
from prepare_prefix_direction import common_observed
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
HORIZONS = (1, 2, 4)
TARGETS = (7, 8, 9)


def forecast(model, x):
    fields, persistence = [], []
    for stop in TARGETS:
        p, b = [], []
        for lead in HORIZONS:
            history = x[:, :, :stop+1-lead]
            length = torch.full((len(x),), lead, device=x.device, dtype=torch.long)
            point, _ = model(history, torch.full_like(length, 2), length)
            p.append(point)
            b.append(history[:, :, -1])
        fields.append(torch.stack(p, dim=2))
        persistence.append(torch.stack(b, dim=2))
    return torch.stack(fields, dim=2), torch.stack(persistence, dim=2)


def truth(x):
    return x[:, :, TARGETS].unsqueeze(3)


def diagonal(point, observed):
    average = point.mean(3, keepdim=True)
    common = observed-average
    spread = average-point
    torch.testing.assert_close(common+spread, observed-point, rtol=0, atol=2e-7)
    return common.squeeze(3), spread


@torch.inference_mode()
def audit(model, x):
    p, _ = forecast(model, x)
    for i, target in enumerate(TARGETS):
        for j, lead in enumerate(HORIZONS):
            altered = x.clone()
            altered[:, :, target+1-lead:] += .234
            changed = forecast(model, altered)[0]
            assert torch.equal(p[:, :, i, j], changed[:, :, i, j])
    known = truth(x)
    f, a = diagonal(p, known)
    shifted, fixed = diagonal(p, known+.3)
    assert torch.equal(fixed, a)
    torch.testing.assert_close(shifted-f, torch.full_like(f, .3), rtol=0, atol=2e-7)


def fit(path, x, order, identity):
    torch.manual_seed(42)
    model = PrefixVelocity().cuda()
    if path and (path / "receipt.json").exists():
        receipt = verify(path)
        assert receipt["definition"] == identity
        model.load_state_dict(torch.load(path / "prefix.pt", map_location="cpu", weights_only=True))
        return model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005)
    log = []
    for step, ix in enumerate(order, 1):
        sample = x[ix]
        point, baseline = forecast(model, sample)
        loss = (point-truth(sample)).square().mean()
        opt.zero_grad(set_to_none=True)
        (loss/UNIT**2).backward()
        gradient = nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if step == 1:
            assert torch.equal(point, baseline) and model.readout.grad.norm() > 0
        if step == 2:
            assert model.encoder[0].weight.grad.norm() > 0
        opt.step()
        log.append([step, float(loss), float((baseline-truth(sample)).square().mean()), float(gradient)])
    audit(model, x[:4])
    if path:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path / "prefix.pt")
        pd.DataFrame(log, columns=("step", "auxiliary_mse", "persistence_mse", "gradient")).to_csv(
            path / "train.csv", index=False)
        save_receipt(path, "receipt.json", definition=identity, updates=len(order),
                     parameters=sum(p.numel() for p in model.parameters()), examples=sum(map(len, order)),
                     new_native_denoises=0, new_confirmation_opened=0)
    return model.eval()


@torch.inference_mode()
def empirical(store, model, panel, fold):
    medium = "measured" if panel.scope.startswith("measured") else "numerical"
    meta = metadata(panel, slice(None), medium)
    x = panel.data["x"]
    x = coarse(common_observed(x, x.new_tensor(meta.rate.to_numpy())))
    mse, persistent, joint = [], [], []
    for part in x.split(32):
        p, b = forecast(model, part)
        given = truth(part)
        c, spread = diagonal(p, given)
        mse.append((p-given).square().mean((1, 4, 5)).cpu())
        persistent.append((b-given).square().mean((1, 4, 5)).cpu())
        joint.append(torch.stack((c.square().mean((1, 3, 4)), spread.square().mean((1, 3, 4, 5))), dim=-1).cpu())
    pair = meta.loc[meta.index.repeat(9)].reset_index(drop=True)
    time = [(t+1, k) for t in TARGETS for k in HORIZONS]
    pair[["observed_index", "auxiliary_lead"]] = np.tile(time, (len(meta), 1))
    pair["auxiliary_mse"] = torch.cat(mse).numpy().reshape(-1)
    pair["persistence_mse"] = torch.cat(persistent).numpy().reshape(-1)
    components = torch.cat(joint).numpy()
    pair["common_mse"] = np.repeat(components[:, :, 0].reshape(-1), 3)
    pair["spread_energy"] = np.repeat(components[:, :, 1].reshape(-1), 3)
    store.append(pair.assign(scope=panel.scope, fold=fold))


def run(smoke):
    bank = MatchedWindows()
    folder = ROOT / "auxiliary"
    order_book = verify(COVERAGE)
    source = dict(code={name: sha_file(ROOT / name) for name in ("PROTOCOL.md", Path(__file__).name)},
                  seed=42, source=bank.provenance, roster=sha_file(COVERAGE / "receipt.json"),
                  observed_targets=list(TARGETS), leads=list(HORIZONS))
    if not smoke:
        folder.mkdir(exist_ok=True)
        definition = folder / "definition.json"
        if not definition.exists():
            write(definition, source)
        assert read_json(definition) == source
    raw, receipts = [], {}
    for fold in range(len(FOLDS)):
        a, _, panels, match, *_ = bank.fold(fold)
        x, meta = training_metadata(bank, fold)
        common = coarse(common_observed(x, x.new_tensor(meta.rate.to_numpy())))
        order_file = COVERAGE / f"order_{fold}.json"
        assert sha_file(order_file) == order_book["products"][order_file.name]
        ids = matched_ids(match, len(a.data["rows"]))
        reindex = {key: j for j, key in enumerate(ids["mixed"])}
        order = [[reindex[j] for j in batch[::2]] for batch in read_json(order_file)["mixed"][:320]]
        model = fit(None if smoke else folder / str(fold), common, order[:4] if smoke else order,
                    None if smoke else sha_file(definition))
        if smoke:
            print("All nine auxiliaries are invariant to altering velocities after their strict issue cutoff", flush=True)
            return
        receipts[str(fold)] = sha_file(folder / str(fold) / "receipt.json")
        seen = set(tensor_keys(x))
        for panel in panels:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            empirical(raw, model, panel, fold)
    values = pd.concat(raw, ignore_index=True)
    values.to_csv(folder / "observed_scores.csv", index=False)
    summary = values.groupby(["scope", "rate", "file", "auxiliary_lead"])[
        ["auxiliary_mse", "persistence_mse", "common_mse", "spread_energy"]
    ].mean().groupby(level=[0, 1, 3]).mean().reset_index()
    summary["relative_pct"] = 100*(1-summary.auxiliary_mse/summary.persistence_mse)
    summary.to_csv(folder / "observed_summary.csv", index=False)
    save_receipt(folder, "receipt.json", definition=sha_file(definition), fits=receipts, updates=960,
                 new_native_denoises=0, new_confirmation_opened=0)
    print(summary.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(cli.parse_args().smoke)
