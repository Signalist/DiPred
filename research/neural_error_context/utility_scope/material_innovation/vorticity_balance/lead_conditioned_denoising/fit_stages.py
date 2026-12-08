"""Train paired lead-conditioned native-stage readouts using existing legal caches."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from episode_model import UNIT
from fit_conditioned import metadata, monitored_loss
from fit_diagonal_correction import AUX, aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_dynamics import SPAN, measure, prepare_input, span_head
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_terminal import assign_donors, training_metadata
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from physical_scores import fit_scores
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from score_supervised import later_only
from stage_readout import ARMS, StageReadout, Stages
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fit42"


def stage_packet(archive, inputs, past, meta, fold, scope, ledger):
    clean, hidden = archive.lookup(past)
    selected = assign_donors(meta)
    keys = np.asarray(tensor_keys(past))
    assert (keys != keys[selected]).all()
    count = meta.assign(scope=scope, fold=fold, input_hash=keys, donor_hash=keys[selected],
                        donor_boundary=meta.boundary.iloc[selected].to_numpy())
    ledger.append(count)
    return Stages(inputs, clean.diff(dim=1).transpose(1, 2), hidden.diff(dim=2),
                  torch.as_tensor(selected, device=past.device))


@torch.inference_mode()
def forecast(net, inputs, name):
    ids = torch.arange(len(inputs), device=inputs.delta_clean.device)
    pairs = [net(inputs, i, name)[:2] for i in ids.split(8)]
    return tuple(torch.cat(fields) for fields in zip(*pairs))


def train(path, inputs, target, schedule, held, arm, identity):
    if path and (path / "receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = StageReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    raw, dev = [], []
    start = perf_counter()
    for step, batch in enumerate(schedule, 1):
        ids = torch.as_tensor(batch, device=target.device)
        p, delta, latent = model(inputs, ids, arm)
        loss = monitored_loss(p, target[ids])
        opt.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        grads = [layer.weight.grad.norm() for layer in (model.decode[-1], model.stage, model.clock_query, model.query[0])]
        if step == 1:
            assert torch.equal(p, inputs.issued.base[ids]) and delta.count_nonzero() == 0 and grads[0] > 0
        if step == 2:
            assert min(grads) > 0
        opt.step()
        values = (*loss, delta.square().mean(), latent.var(unbiased=False), clipped, *grads)
        raw.append([step, perf_counter()-start, *torch.stack(values).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, item, _ in held:
                dev.append([step, panel.scope, *measure(panel, forecast(model, item, arm)[0])])
    columns = ("step", "seconds", "mse", "first", "early5", "late5", "update_energy", "state_variance",
               "gradient", "head_gradient", "stage_gradient", "lead_gradient", "query_gradient")
    table = pd.DataFrame(raw, columns=columns)
    assert np.isfinite(table).all().all()
    if not path:
        print(f"{arm}: exact initialization, active per-lead state and stage gradients", flush=True)
        return
    table.to_csv(path / "train.csv", index=False)
    columns = ("step", "scope", "mse", "mse_2_20", "first", "early5", "late5")
    pd.DataFrame(dev, columns=columns).to_csv(path / "validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=identity, arm=arm, seed=42, updates=len(schedule),
                 parameters=sum(v.numel() for v in model.parameters()), distinct_windows=len(inputs),
                 examples=sum(map(len, schedule)), new_native_denoises=0, new_confirmation_opened=0)


def restore(path, step):
    w = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][w.name] == sha_file(w)
    model = StageReadout().cuda().eval()
    model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    return model


def run(smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, auxiliary, span = map(verify, (COVERAGE, BASIS, EXPERTS, AUX, SPAN))
    spec = OUT / "definition.json"
    files = ("PROTOCOL.md", Path(__file__).name, "stage_readout.py")
    identity = dict(code={f: sha_file(ROOT / f) for f in files}, source=bank.provenance,
                    cache=sha_file(RECORD / "receipt.json"), freeze=sha_file(SPAN / "receipt.json"),
                    schedule=sha_file(COVERAGE / "receipt.json"), support=sha_file(AUX / "receipt.json"),
                    arms=list(ARMS), steps=list(STEPS), seed=42)
    if not smoke:
        OUT.mkdir(exist_ok=True)
        if not spec.exists():
            write(spec, identity)
        assert read_json(spec) == identity
    raw, signed, ledger, fits = [], [], [], {}
    for fold in range(len(FOLDS)):
        source, y, order, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        prefix, anchor = aux(fold, auxiliary), span_head(fold, span)
        x, meta = training_metadata(bank, fold)
        training = stage_packet(archive, prepare_input(source, prefix, anchor), x, meta, fold, "source", ledger)
        targets = []
        for panel, item, p in held:
            scope = "measured" if panel.scope.startswith("measured") else "numerical"
            held_meta = metadata(panel, slice(None), scope)
            inputs = stage_packet(archive, prepare_input(item, prefix, anchor), panel.data["x"], held_meta,
                                  fold, panel.scope, ledger)
            targets.append((panel, inputs, p))
            records(raw, panel, fold, "span_anchor", 0, 42, inputs.issued.base.cpu())
            records(raw, panel, fold, "issued_experts", 0, 42, p.cpu())
        for arm in ARMS:
            if smoke:
                train(None, training, y, order[:4], [], arm, None)
                continue
            path = OUT / str(fold) / arm
            train(path, training, y, order, targets, arm, sha_file(spec))
            fits[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                model = restore(path, step)
                for panel, inputs, _ in targets:
                    p, delta = forecast(model, inputs, arm)
                    records(raw, panel, fold, arm, step, 42, p.cpu())
                    if step == STEPS[-1]:
                        diagnostics(signed, panel, arm, fold, panel.data["y"]-inputs.issued.base, delta)
            print("fold", fold, arm, "complete", flush=True)
        if smoke:
            return
    results = with_columns(pd.DataFrame(raw))
    key = ["scope", "fold", "file", "rate", "boundary", "arm", "checkpoint"]
    assert not results.duplicated(key+["lead"]).any() and results.groupby(key).lead.nunique().eq(20).all()
    results.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    terms = pd.concat(signed, ignore_index=True)
    np.testing.assert_allclose(terms.reference_mse-terms.twice_alignment+terms.action_energy,
                               terms.corrected_mse, rtol=3e-6, atol=2e-9)
    terms.to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(ledger, ignore_index=True).to_csv(OUT / "donors.csv.gz", index=False, compression=GZIP)
    pairs = [(name, ref) for name in ARMS for ref in ("span_anchor", "issued_experts")]
    pairs += [(ARMS[0], ref) for ref in ARMS[1:]]
    score = pd.concat((fit_scores(results, pairs, STEPS), later_only(results, pairs)), ignore_index=True)
    score.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", definition=sha_file(spec), fits=fits, updates=len(fits)*480,
                 new_native_denoises=0, new_confirmation_opened=0)
    show = score.query("rate==0 and view=='full' and checkpoint==480 and metric=='mse'")
    print(show[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    a = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(a.smoke)
