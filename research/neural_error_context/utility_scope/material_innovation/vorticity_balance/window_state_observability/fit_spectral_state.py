"""Isolate the transition norm from the learned signed-support residual state."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file, write
from fit_expanded_anchor import OUT as ANCHOR, fit_reader
from fit_identified_transition import IdentifiedState, channel, pairs, tile
from fit_larger_sources import OUT as LARGER, older
from fit_operator import predict as direct_predict
from fit_shared_state import OUT as PREVIOUS, STEPS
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
OUT = ROOT / "spectral"
ARMS = ("spectral_recurrent", "spectral_parallel", "spectral_zero_initial")
BOUND = .98


class SpectralState(IdentifiedState):
    def forward(self, observations, error, query, direct, arm, reset=False):
        observed = self.error(error).tanh()
        initial = tile(observed)[:, :, :, -1:]
        if arm == "spectral_zero_initial" or reset:
            initial = torch.zeros_like(initial)
        past = self.drive(observations).tanh()
        transition, forcing = identify(pairs(observed, False), pairs(past, True), pairs(observed, True), "global")
        # The globally pooled map is identical at each spatial site.
        transition = transition[:, :1, :1]
        norm = torch.linalg.matrix_norm(transition, ord=2, dim=(-1, -2), keepdim=True)
        bounded = transition / (norm / BOUND).clamp_min(1)
        values = tile((self.drive(query) + self.native(direct[:, 8:10])).tanh()) @ forcing[:, :1, :1]
        if arm == "spectral_parallel":
            state = (initial @ bounded + values).tanh()
        else:
            rollout = []
            state = initial
            for f in values.split(1, dim=3):
                state = (state @ bounded + f).tanh()
                rollout.append(state)
            state = torch.cat(rollout, dim=3)
        q = self.query(direct)
        z = self.output(torch.cat((q, q.mean(dim=2, keepdim=True).expand_as(q), channel(state)), dim=1))
        prediction = F.interpolate(z, size=(20, 32, 64), mode="trilinear", align_corners=True) * SCALE
        return prediction, state, norm


def train(features, anchor, target, schedule, location, definition, arm):
    location.mkdir(parents=True, exist_ok=True)
    note = location / "receipt.json"
    if note.exists():
        previous = read_json(note)
        assert previous["definition"] == definition and read_json(location / "draws.json") == schedule
        assert all(sha_file(location / p) == h for p, h in previous["products"].items())
        return
    torch.manual_seed(42)
    net = SpectralState().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00045, weight_decay=.001)
    trace = []
    for step, j in enumerate(schedule, 1):
        value, state, norm = net(*(x[j] for x in features), arm)
        result = anchor[j] + value
        if step == 1:
            assert torch.equal(result, anchor[j])
        loss = ((result - target[j]) / SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), .5)
        e = net.error.weight.grad.norm()
        if step == 2:
            assert e > 0
        optimizer.step()
        entry = (loss.mean(), loss[:, :, 0].mean(), loss[:, :, :5].mean(), loss[:, :, -5:].mean(),
                 value.square().mean(), state.var(unbiased=False), grad, e, norm.mean())
        trace.append([step, *torch.stack(entry).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), location / f"step{step}.pt")
    history = pd.DataFrame(trace, columns=["step", "mse", "first", "early5", "late5", "correction_energy",
                                         "state_var", "grad", "support_grad", "unclipped_spectral_norm"])
    assert np.isfinite(history.to_numpy()).all()
    history.to_csv(location / "train.csv", index=False)
    write(location / "draws.json", schedule)
    write(note, dict(definition=definition, updates=len(trace), parameters=sum(p.numel() for p in net.parameters()),
                     products={p.name: sha_file(p) for p in location.iterdir() if p != note}))


def restore(location, step):
    path = location / f"step{step}.pt"
    assert sha_file(path) == read_json(location / "receipt.json")["products"][path.name]
    model = SpectralState().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def evaluate(model, features, arm):
    forecasts, memory = [], []
    for q in zip(*(v.split(8) for v in features)):
        fields, active, _ = model(*q, arm)
        forecasts.append(fields)
        if arm == "spectral_recurrent":
            off = model(*q, arm, reset=True)[1]
            memory.append(torch.stack(((active - off).square().mean((1, 2, 4)).sqrt(),
                                       active.square().mean((1, 2, 4)).sqrt()), dim=-1))
    return torch.cat(forecasts), None if not memory else torch.cat(memory).cpu().numpy()


def run():
    seed = 42
    panels, features, evidence = load_panels()
    additional, extra = older()
    prior = PREVIOUS / str(seed)
    source_note = ANCHOR / str(seed) / "receipt.json"
    anchor = read_json(source_note)
    archive = CACHE / anchor["oof_cache"]
    assert sha_file(archive) == anchor["oof_sha256"]
    oof = torch.load(archive, map_location="cpu", weights_only=False)["folds"]
    expanded = LARGER / str(seed)
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    structure = out / "definition.json"
    config = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "SPECTRAL_PROTOCOL.md"),
                  earlier=sha_file(prior / "receipt.json"), since=sha_file(source_note), data=evidence,
                  extra=extra, expanded=sha_file(expanded / "receipt.json"), seed=seed,
                  arms=ARMS, bound=BOUND, steps=STEPS)
    config = dict(config, arms=list(ARMS), steps=list(STEPS))
    if structure.exists():
        assert read_json(structure) == config
    else:
        write(structure, config)
    records, states, fits = [], [], {}
    for fold, held in enumerate(FOLDS):
        batch = fold_bundle(panels, features, additional, held)
        keys = ["file", "boundary", "rate", "group"]
        source_keys = list(batch["rows"][keys].itertuples(index=False, name=None))
        anchor_keys = [tuple(row[k] for k in keys) for row in oof[fold]["index"]]
        assert source_keys == anchor_keys
        base = oof[fold]["anchor"].cuda()
        draws = schedule(batch, list(range(len(base))), seed + fold)
        control = prior / str(fold) / "shared_recurrent"
        assert draws == read_json(control / "draws.json")
        direct = fit_reader(expanded, fold)
        holdout = []
        for scope, panel, data in zip(PANEL_NAMES, panels, features):
            _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
            lookup = panel["rows"].iloc[ids][keys]
            assert not set(lookup.file) & set(batch["rows"].file)
            a = direct_predict(direct, data, ids, "solve_blank").cuda()
            holdout.append((scope, inputs(panel, ids), tuple(x[ids] for x in data["features"]), a, lookup))
        for arm in ARMS:
            target = out / str(fold) / arm
            train(batch["features"], base, batch["y"], draws, target, sha_file(structure), arm)
            fits[f"{fold}/{arm}"] = sha_file(target / "receipt.json")
            for step in STEPS:
                model = restore(target, step)
                for scope, inputs_for_score, design, outer_anchor, lookup in holdout:
                    value, memory = evaluate(model, design, arm)
                    forecast = outer_anchor + value
                    records.extend(dict(r, scope=scope) for r in readouts(
                        inputs_for_score, forecast, arm, step, seed, "numerical", fold))
                    if memory is not None:
                        for lead in range(20):
                            states.append(lookup.assign(scope=scope, step=step, lead=lead + 1,
                                                        init_rms=memory[:, lead, 0], state_rms=memory[:, lead, 1]))
            print(fold, arm, "complete", flush=True)
    q = pd.DataFrame(records)
    q = q.assign(first=q.mse.where(q.lead.eq(1)), early5=q.mse.where(q.lead.le(5)), late5=q.mse.where(q.lead.ge(16)))
    records = pd.concat([q, checked(prior, "physical_leads.csv.gz")], ignore_index=True)
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint"]
    assert not records.duplicated(key + ["lead"]).any() and records.groupby(key).lead.nunique().eq(20).all()
    forecasts, memory = (out / name for name in ("physical_leads.csv.gz", "initial_state.csv"))
    records.to_csv(forecasts, index=False, compression=GZIP)
    pd.concat(states, ignore_index=True).to_csv(memory, index=False)
    write(out / "receipt.json", dict(definition=sha_file(structure), fits=fits, updates=480 * len(fits),
          new_native_denoises=0, new_confirmation_opened=0, products={f.name: sha_file(f) for f in (forecasts, memory)}))


if __name__ == "__main__":
    run()
