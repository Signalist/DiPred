"""Fit a local temporal-direction readout and exactly matched alternatives."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from episode_model import UNIT
from fit_conditioned import monitored_loss
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_dynamics import measure
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive, RECORD
from phase_direction_model import ARMS, PhaseCorrection, predict, prepare
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import issued
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fits"


def train(path, x, y, order, held, arm, definition, seed):
    if path and (path / "receipt.json").exists():
        assert verify(path)["definition"] == definition
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = PhaseCorrection().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    raw, dev = [], []
    for step, batch in enumerate(order, 1):
        ids = torch.as_tensor(batch, device=y.device)
        point, update, timing, state = model(x, ids, arm)
        mse = monitored_loss(point, y[ids])
        opt.zero_grad(set_to_none=True)
        (mse[0]/UNIT**2).backward()
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        grads = [m.weight.grad.norm() for m in (model.key, model.value[0], model.query[0])]
        left, right = model.decode[-1].weight.grad.chunk(2, dim=0)
        if step == 1:
            assert torch.equal(point, x.pair.anchor[ids]) and update.count_nonzero() == 0
            assert left.norm() > 0 and right.norm() > 0
        if step == 2:
            assert min(grads) > 0
        opt.step()
        moments = (*mse, update.square().mean(), timing.square().mean(), state.var(unbiased=False), total,
                   left.norm(), right.norm(), *grads)
        raw.append([step, *torch.stack(moments).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path/f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, details, _ in held:
                dev.append([step, panel.scope, *measure(panel, predict(model, details, arm)[0])])
    cols = ("step", "mse", "first", "early5", "late5", "update_energy", "phase_energy", "state_variance",
            "gradient", "free_head_grad", "phase_head_grad", "key_grad", "value_grad", "query_grad")
    table = pd.DataFrame(raw, columns=cols)
    assert np.isfinite(table).all().all()
    if not path:
        print(f"{arm}: anchor unchanged; both readout halves and contextual features received gradients", flush=True)
        return
    table.to_csv(path/"train.csv", index=False)
    pd.DataFrame(dev, columns=("step", "scope", "mse", "mse_2_20", "first", "early5", "late5")).to_csv(
        path/"validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=definition, arm=arm, seed=seed, updates=len(order),
                 parameters=sum(v.numel() for v in model.parameters()), examples=sum(map(len, order)),
                 distinct_windows=len(x), new_native_denoises=0, new_confirmation_opened=0)


def load(path, step):
    weights = path/f"step{step}.pt"
    assert read_json(path/"receipt.json")["products"][weights.name] == sha_file(weights)
    model = PhaseCorrection().cuda().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model


def audit_geometry(x):
    active = x.norm.squeeze(-1) > 1e-8
    for d in (x.direction, x.rotated):
        torch.testing.assert_close(d.norm(dim=-1)[active], torch.ones_like(x.norm.squeeze(-1)[active]),
                                   rtol=2e-8, atol=2e-8)
        assert (d.unsqueeze(3)*x.axes).sum(-1).abs().amax() < 2e-8
    assert (x.direction*x.rotated).sum(-1).abs().amax() < 2e-8


def run(smoke, seed):
    bank, archive = MatchedWindows(), HiddenArchive()
    cov, basis, experts, pref = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    target = OUT/str(seed)
    setup = target/"definition.json"
    identity = dict(code={k: sha_file(ROOT/k) for k in ("PROTOCOL.md", Path(__file__).name, "phase_direction_model.py")},
                    sources=bank.provenance, cache=sha_file(RECORD/"receipt.json"), schedule=sha_file(COVERAGE/"receipt.json"),
                    fixed=sha_file(EXPERTS/"receipt.json"), auxiliary=sha_file(AUX/"receipt.json"),
                    arms=list(ARMS), seed=seed, steps=list(STEPS))
    if not smoke:
        target.mkdir(parents=True, exist_ok=True)
        if not setup.exists():
            write(setup, identity)
        assert read_json(setup) == identity
    raw, signed, fits = [], [], {}
    for fold in range(len(FOLDS)):
        item, y, order, held = batches(bank, archive, fold, cov, basis, experts, held=not smoke)
        p = issued(item, torch.arange(len(item), device=y.device))
        x, _ = training_metadata(bank, fold)
        models = auxiliary(fold, pref)
        src = prepare(item, p, x, models)
        audit_geometry(src)
        if smoke:
            for arm in ARMS:
                train(None, src, y, order[:5], [], arm, None, seed)
            return
        evaluate = [(panel, prepare(legal, anchor, panel.data["x"], models), anchor)
                    for panel, legal, anchor in held]
        for panel, details, anchor in evaluate:
            audit_geometry(details)
            records(raw, panel, fold, "issued_experts", 0, seed, anchor.cpu())
        for arm in ARMS:
            path = target/str(fold)/arm
            train(path, src, y, order, evaluate, arm, sha_file(setup), seed)
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for step in STEPS:
                model = load(path, step)
                for panel, details, p in evaluate:
                    point, delta, local = predict(model, details, arm)
                    records(raw, panel, fold, arm, step, seed, point.cpu())
                    if step == STEPS[-1]:
                        error = panel.data["y"]-p
                        for label, action in (("entire", delta), ("phase", local), ("free", delta-local)):
                            diagnostics(signed, panel, arm+"_"+label, fold, error, action)
            print(f"fold {fold} {arm} complete", flush=True)
    values = with_columns(pd.DataFrame(raw))
    fields = ["scope", "fold", "file", "rate", "boundary", "arm", "seed", "checkpoint"]
    assert not values.duplicated(fields+["lead"]).any() and values.groupby(fields).lead.nunique().eq(20).all()
    values.to_csv(target/"physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(signed, ignore_index=True).assign(seed=seed, checkpoint=480).to_csv(
        target/"signed_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(target, "receipt.json", definition=sha_file(setup), fits=fits, updates=len(fits)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.smoke, args.seed)
