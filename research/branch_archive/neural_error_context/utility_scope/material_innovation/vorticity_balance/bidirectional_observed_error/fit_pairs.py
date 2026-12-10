"""Fit forward and backward auxiliary velocities on the actual observed segments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from fit_conditioned import metadata
from fit_dictionary import COVERAGE
from fit_horizon_state import save_receipt, verify
from fit_terminal import training_metadata
from hidden_cache import tensor_keys
from medium_matching import matched_ids
from observed_pairs import DIRECTIONS, HORIZONS, SUPPORT, TARGETS, audit, forecast, split_errors
from prefix_model import PrefixVelocity
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
AUX = ROOT / "auxiliary"
UPDATES = 320


def restore(path):
    fit = verify(path)
    assert sha_file(path / "prefix.pt") == fit["products"]["prefix.pt"]
    net = PrefixVelocity().cuda().eval()
    net.load_state_dict(torch.load(path / "prefix.pt", weights_only=True, map_location="cpu"))
    return net


def auxiliary(fold, receipt):
    result = {}
    for arm in DIRECTIONS:
        path = AUX / str(fold) / arm
        assert sha_file(path / "receipt.json") == receipt["fits"][f"{fold}/{arm}"]
        result[arm] = restore(path)
    return result


def train(folder, data, rates, schedule, direction, setup):
    if folder and (folder / "receipt.json").exists():
        assert verify(folder)["definition"] == setup
        return restore(folder)
    torch.manual_seed(42)
    model = PrefixVelocity().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005)
    raw = []
    for step, batch in enumerate(schedule, 1):
        point, initial, target = forecast(model, data[batch], rates[batch], direction)
        score = (point-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        (score/UNIT**2).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        head, encoder = model.readout.grad.norm(), model.encoder[0].weight.grad.norm()
        if step == 1:
            assert torch.equal(point, initial) and head > 0
        if step == 2:
            assert encoder > 0
        optimizer.step()
        baseline = (initial-target).square().mean()
        raw.append([step, *torch.stack((score, baseline, norm, head, encoder)).detach().cpu().tolist()])
    log = pd.DataFrame(raw, columns=("step", "mse", "persistence_mse", "gradient", "head_gradient",
                                     "encoder_gradient"))
    assert np.isfinite(log).all().all()
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), folder / "prefix.pt")
        log.to_csv(folder / "train.csv", index=False)
        save_receipt(folder, "receipt.json", definition=setup, direction=direction, seed=42,
                     updates=len(raw), examples=sum(map(len, schedule)),
                     parameters=sum(p.numel() for p in model.parameters()), denoises=0)
    return model.eval()


@torch.no_grad()
def measure(models, panel, order, x, rates, fold):
    batches = {arm: [] for arm in DIRECTIONS}
    for positions in torch.arange(len(x), device=x.device).split(24):
        for arm in DIRECTIONS:
            batches[arm].append(forecast(models[arm], x[positions], rates[positions], arm))
    f, f0, observed = [torch.cat(p) for p in zip(*batches["forward"])]
    b, b0, _ = [torch.cat(p) for p in zip(*batches["backward"])]
    even, odd = split_errors(f, b, observed)
    parts = {"forward_mse": (observed-f).square(), "backward_mse": (observed-b).square(),
             "forward_persistence": (observed-f0).square(), "backward_persistence": (observed-b0).square(),
             "even_energy": even.square(), "odd_energy": odd.square(), "even_odd_alignment": even*odd}
    roster = order.loc[order.index.repeat(len(TARGETS)*len(HORIZONS))].reset_index(drop=True)
    roster[["target_index", "lag"]] = np.tile([(t, l) for t in TARGETS for l in HORIZONS], (len(order), 1))
    for name, values in parts.items():
        roster[name] = values.mean((1, 4, 5)).cpu().numpy().reshape(-1)
    return roster.assign(scope=panel.scope, fold=fold)


def run(smoke):
    bank = MatchedWindows()
    coverage = verify(COVERAGE)
    design = AUX / "definition.json"
    inputs = dict(code={k: sha_file(ROOT / k) for k in ("PROTOCOL.md", "observed_pairs.py", Path(__file__).name)},
                  data=bank.provenance, schedule=sha_file(COVERAGE / "receipt.json"), seed=42,
                  targets=list(TARGETS), support=SUPPORT, lags=list(HORIZONS), updates_per_direction=UPDATES,
                  directions=list(DIRECTIONS), auxiliary_labels_within_20=True)
    if not smoke:
        AUX.mkdir(exist_ok=True)
        if not design.exists():
            write(design, inputs)
        assert read_json(design) == inputs
    raw, receipts = [], {}
    for fold in range(len(FOLDS)):
        a, _, panels, matching, *_ = bank.fold(fold)
        past, meta = training_metadata(bank, fold)
        x = coarse(past)
        rates = past.new_tensor(meta.rate.to_numpy())
        order = COVERAGE / f"order_{fold}.json"
        assert sha_file(order) == coverage["products"][order.name]
        combined = matched_ids(matching, len(a.data["rows"]))
        relabel = {k: i for i, k in enumerate(combined["mixed"])}
        schedule = [[relabel[k] for k in batch] for batch in read_json(order)["mixed"][:UPDATES]]
        models = {}
        for arm in DIRECTIONS:
            path = None if smoke else AUX / str(fold) / arm
            models[arm] = train(path, x, rates, schedule[:4] if smoke else schedule, arm,
                                None if smoke else sha_file(design))
            if not smoke:
                receipts[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
        audit(models, x[:4], rates[:4])
        print(f"fold {fold}: matched two-sided support and all 24 strict-cutoff checks passed", flush=True)
        if smoke:
            return
        keys = set(tensor_keys(past))
        for p in panels:
            medium = "measured" if p.scope.startswith("measured") else "numerical"
            order = metadata(p, slice(None), medium)
            held = p.data["x"]
            assert keys.isdisjoint(tensor_keys(held))
            physical_rate = held.new_tensor(order.rate.to_numpy())
            raw.append(measure(models, p, order, coarse(held), physical_rate, fold))
    result = pd.concat(raw, ignore_index=True)
    result.to_csv(AUX / "observed.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    fields = ["forward_mse", "backward_mse", "forward_persistence", "backward_persistence",
              "even_energy", "odd_energy", "even_odd_alignment"]
    group = ["scope", "rate", "lag"]
    table = result.groupby(group+["file"])[fields].mean().groupby(level=group).mean().reset_index()
    for arm in DIRECTIONS:
        table[arm+"_gain_pct"] = 100*(1-table[arm+"_mse"]/table[arm+"_persistence"])
    table.to_csv(AUX / "summary.csv", index=False)
    save_receipt(AUX, "receipt.json", definition=sha_file(design), fits=receipts, updates=len(receipts)*UPDATES,
                 new_native_denoises=0, new_confirmation_opened=0)
    print(table.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(cli.parse_args().smoke)
