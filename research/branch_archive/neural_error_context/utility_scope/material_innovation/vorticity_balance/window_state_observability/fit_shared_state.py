"""Train a spatial residual state from per-window shared transition statistics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file, write
from fit_expanded_anchor import OUT as ANCHOR, fit_reader
from fit_identified_transition import OUT as PREVIOUS, IdentifiedState, channel, pairs, tile
from fit_larger_sources import OUT as LARGER, older
from fit_operator import predict as direct_predict
from fit_signed_state import inputs, readouts, schedule
from local_context_operator import SCALE
from probe_repeatability import PANEL_NAMES, load_panels
from probe_state import identify
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_expanded_controls import fold_bundle


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fit"
STEPS = (160, 480)
ARMS = {
    "shared_recurrent": ("global", "recurrent", True),
    "shared_parallel": ("global", "parallel", True),
    "shared_shift": ("global", "shift", True),
    "shared_blank": ("global", "blank", True),
    "shared_previous_driver": ("global", "recurrent", False),
    "neighbor_recurrent": ("neighbors", "recurrent", True),
    "local_recurrent": ("local", "recurrent", True),
    "observed_persistence": ("global", "persistent", True),
}


class SharedState(IdentifiedState):
    def forward(self, observations, error, query, direct, arm):
        scope, mode, destination = ARMS[arm]
        encoded = self.error(error).tanh()
        recent = tile(encoded)[:, :, :, -1:]
        support = self.drive(observations).tanh()
        previous, later = pairs(encoded, False), pairs(encoded, True)
        driver = pairs(support, destination)
        if mode == "shift":
            later = later.unflatten(3, (3, 3)).roll(1, dims=3).flatten(3, 4)
        recurrent, forced = identify(previous, driver, later, scope)
        norm = recurrent.square().sum((-1, -2), keepdim=True).add(1e-12).sqrt()
        recurrent = recurrent / (norm / .9).clamp_min(1)
        incoming = tile((self.drive(query) + self.native(direct[:, 8:10])).tanh())
        driven = incoming @ forced
        if mode == "blank":
            state = driven * 0
        elif mode == "persistent":
            state = recent.expand_as(driven)
        elif mode == "parallel":
            state = (recent @ recurrent + driven).tanh()
        else:
            stages = []
            state = recent
            for value in driven.split(1, dim=3):
                state = (state @ recurrent + value).tanh()
                stages.append(state)
            state = torch.cat(stages, dim=3)
        stem = self.query(direct)
        whole = stem.mean(dim=2, keepdim=True).expand_as(stem)
        raw = self.output(torch.cat((stem, whole, channel(state)), dim=1))
        correction = F.interpolate(raw, size=(20, 32, 64), mode="trilinear", align_corners=True) * SCALE
        return correction, state, recurrent


def train(source, anchor, arm, location, draws, definition, seed):
    location.mkdir(parents=True, exist_ok=True)
    note = location / "receipt.json"
    if note.is_file():
        seen = read_json(note)
        assert seen["definition"] == definition and read_json(location / "draws.json") == draws
        assert all(sha_file(location / name) == value for name, value in seen["products"].items())
        return
    torch.manual_seed(seed)
    net = SharedState().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00045, weight_decay=.001)
    data = source["features"]
    trace = []
    for step, batch in enumerate(draws, 1):
        correction, state, matrix = net(*(v[batch] for v in data), arm)
        prediction = anchor[batch] + correction
        if step == 1:
            assert torch.equal(prediction, anchor[batch])
        loss = ((prediction - source["y"][batch]) / SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), .5)
        support_grad = net.error.weight.grad.norm()
        if step == 2:
            assert (support_grad.item() > 0) == (arm != "shared_blank")
        optimizer.step()
        values = (loss.mean(), loss[:, :, 0].mean(), loss[:, :, :5].mean(), loss[:, :, -5:].mean(),
                  correction.square().mean(), state.var(unbiased=False), grad, support_grad, matrix.square().mean())
        trace.append([step, *torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), location / f"step{step}.pt")
    table = pd.DataFrame(trace, columns=["step", "mse", "first", "early5", "late5", "correction_energy",
                                         "state_var", "grad", "support_grad", "transition_energy"])
    assert np.isfinite(table.to_numpy()).all()
    table.to_csv(location / "train.csv", index=False)
    write(location / "draws.json", draws)
    write(note, dict(definition=definition, updates=len(trace), parameters=sum(p.numel() for p in net.parameters()),
                     products={f.name: sha_file(f) for f in location.iterdir() if f != note}))


def restore(location, step):
    archive = location / f"step{step}.pt"
    assert sha_file(archive) == read_json(location / "receipt.json")["products"][archive.name]
    model = SharedState().cuda().eval()
    model.load_state_dict(torch.load(archive, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def predict(model, features, arm):
    return torch.cat([model(*pieces, arm)[0] for pieces in zip(*(f.split(8) for f in features))])


def run(seed):
    panels, encoded, identity = load_panels()
    addition, extra = older()
    parent = ANCHOR / str(seed)
    anchor_proof = read_json(parent / "receipt.json")
    cache = CACHE / anchor_proof["oof_cache"]
    assert sha_file(cache) == anchor_proof["oof_sha256"]
    oof = torch.load(cache, map_location="cpu", weights_only=False)["folds"]
    earlier = LARGER / str(seed)
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    definition = out / "definition.json"
    metadata = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"),
                    estimator=sha_file(ROOT / "probe_state.py"), data=identity, extra=extra,
                    anchor=sha_file(parent / "receipt.json"), outer=sha_file(earlier / "receipt.json"),
                    seed=seed, arms=list(ARMS), steps=list(STEPS))
    if definition.exists():
        assert read_json(definition) == metadata
    else:
        write(definition, metadata)
    fits, records = {}, []
    for fold, held in enumerate(FOLDS):
        source = fold_bundle(panels, encoded, addition, held)
        source_keys = list(source["rows"][["file", "boundary", "rate", "group"]].itertuples(index=False, name=None))
        reference_keys = [(row["file"], row["boundary"], row["rate"], row["group"]) for row in oof[fold]["index"]]
        assert source_keys == reference_keys
        anchor = oof[fold]["anchor"].cuda()
        order = schedule(source, list(range(len(source_keys))), seed + fold)
        model_a = fit_reader(earlier, fold)
        holdouts = []
        for scope, panel, features in zip(PANEL_NAMES, panels, encoded):
            _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
            assert not set(panel["rows"].iloc[ids].file) & set(source["rows"].file)
            a = direct_predict(model_a, features, ids, "solve_blank").cuda()
            holdouts.append((scope, inputs(panel, ids), tuple(x[ids] for x in features["features"]), a))
        for arm in ARMS:
            sub = out / str(fold) / arm
            train(source, anchor, arm, sub, order, sha_file(definition), seed)
            fits[f"{fold}/{arm}"] = sha_file(sub / "receipt.json")
            for step in STEPS:
                current = restore(sub, step)
                for scope, inputs_for_score, features, a in holdouts:
                    forecast = a + predict(current, features, arm)
                    records.extend(dict(row, scope=scope) for row in readouts(
                        inputs_for_score, forecast, arm, step, seed, "numerical", fold))
            print(seed, fold, arm, "completed", flush=True)
    table = pd.DataFrame(records)
    table = table.assign(first=table.mse.where(table.lead.eq(1)),
                         early5=table.mse.where(table.lead.le(5)), late5=table.mse.where(table.lead.ge(16)))
    history = PREVIOUS / str(seed)
    if (history / "receipt.json").exists():
        baselines = checked(history, "physical_leads.csv.gz")
    else:
        baselines = checked(parent, "physical_leads.csv.gz")
    table = pd.concat([table, baselines], ignore_index=True)
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint"]
    assert not table.duplicated(key + ["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    product = out / "physical_leads.csv.gz"
    table.to_csv(product, index=False, compression=GZIP)
    write(out / "receipt.json", dict(definition=sha_file(definition), fits=fits, updates=len(fits) * STEPS[-1],
          new_native_denoises=0, new_confirmation_opened=0, products={product.name: sha_file(product)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    run(parser.parse_args().seed)
