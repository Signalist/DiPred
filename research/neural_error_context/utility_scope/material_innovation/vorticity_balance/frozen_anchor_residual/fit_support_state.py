"""Train matched support-state heads without changing either frozen reference."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from episode_model import UNIT
from fit_dictionary import BASIS, EXPERTS
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_reference import ROOT, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import geometry
from ridge_data import FOLDS
from run_innovations import read_json
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from source_geometry import OUT as GRIDS
from state_examples import prepare_fold, schedule
from support_state import ARMS, SupportState, predict
from train_prefix import configure

OUT = ROOT / "state_fits"
BASE = "strong_frozen"
STEPS = (120, 240)
COMPETITORS = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical")
MONITOR = ("mse", "first", "early5", "late5")


def monitor(point, target):
    loss = (point - target).square()
    return loss.mean(), loss[:, :, 0].mean(), loss[:, :, :5].mean(), loss[:, :, -5:].mean()


def fit(folder, source, truth, held, draw, arm, seed, definition):
    if (folder / "receipt.json").is_file():
        assert verify(folder)["definition"] == definition
        return
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = SupportState().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    started = perf_counter()
    trace, checks = [], []
    for step, ids in enumerate(torch.as_tensor(draw, device=truth.device), 1):
        point, delta, state = model(source, ids, arm)
        loss = monitor(point, truth[ids])
        opt.zero_grad(set_to_none=True)
        (loss[0] / UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        active = [layer.weight.grad.norm() for layer in
                  (model.readout[-1], model.query[0], model.value[0], model.key, model.lookup)]
        if step == 1:
            assert torch.equal(point, source.anchor[ids]) and bool(active[0] > 0)
        if step == 2:
            assert min(active) > 0, (arm, active)
        opt.step()
        numbers = (*loss, delta.square().mean(), delta.mean(2).square().mean(), state.var(),
                   gradient, *active)
        trace.append([step, perf_counter() - started, *torch.stack(numbers).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(), folder / f"step{step}.pt")
        if step % 40 == 0:
            for panel, data, _ in held:
                prediction, _ = predict(model, data, arm)
                mse = (prediction - panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                lead = pd.DataFrame(mse).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                checks.append([step, panel.scope, lead.mean(), lead.iloc[0],
                               lead.iloc[:5].mean(), lead.iloc[-5:].mean()])
    cols = ["step", "seconds", *MONITOR, "energy", "window_mean_energy", "state_variance", "gradient",
            "readout_grad", "query_grad", "value_grad", "key_grad", "lookup_grad"]
    assert np.isfinite(trace).all()
    pd.DataFrame(trace, columns=cols).to_csv(folder / "train.csv", index=False)
    pd.DataFrame(checks, columns=["step", "scope", *MONITOR]).to_csv(folder / "validation.csv", index=False)
    save_receipt(folder, "receipt.json", definition=definition, arm=arm, seed=seed,
                 parameters=sum(p.numel() for p in model.parameters()), examples=draw.size,
                 distinct_windows=len(np.unique(draw)), updates=len(draw), new_native_denoises=0)


def restore(folder, step):
    path = folder / f"step{step}.pt"
    assert sha_file(path) == verify(folder)["products"][path.name]
    model = SupportState().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def runtime(model, data, arm):
    ids = torch.arange(1, device=data.anchor.device)
    for _ in range(3):
        model(data, ids, arm)
    torch.cuda.synchronize()
    start = perf_counter()
    count = 20
    for _ in range(count):
        model(data, ids, arm)
    torch.cuda.synchronize()
    return 1e3 * (perf_counter() - start) / count


def evaluate(panel, data, cut, arm, checkpoint, seed, fold, stats, action):
    result, delta = predict(cut, data, arm)
    records(stats, panel, fold, arm, checkpoint, seed, result.cpu())
    if checkpoint == STEPS[-1]:
        diagnostics(action, panel, arm, fold, panel.data["y"] - data.anchor, delta)


def run(seed):
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    bank, archive = MatchedWindows(), HiddenArchive()
    rows, _, coordinates = geometry()
    config = dict(basis=verify(BASIS), experts=verify(EXPERTS))
    refs, hashes = reference_receipts()
    verified_short = verify(AUX)
    verified_grids = verify(GRIDS)
    code = ("STATE_PROTOCOL.md", "state_examples.py", "support_state.py", "fit_support_state.py",
            "audit_remaining_directions.py", "frozen_reference.py")
    design = dict(seed=seed, stages=sha_file(RECORD / "receipt.json"),
                  source_grids=sha_file(GRIDS / "receipt.json"), geometry=coordinates,
                  code={f: sha_file(ROOT / f) for f in code}, refs=hashes, data=bank.provenance,
                  experts=sha_file(EXPERTS / "receipt.json"), short=sha_file(AUX / "receipt.json"),
                  steps=list(STEPS), variants=list(ARMS))
    definition = out / "definition.json"
    if not definition.exists():
        write(definition, design)
    assert read_json(definition) == design and verified_grids["velocity_values_read"] == 0
    stats, action, registries, draws, times, train_risk, fit_hashes = [], [], [], [], [], [], {}
    for fold in range(len(FOLDS)):
        start = perf_counter()
        short_net = auxiliary(fold, verified_short)["forward"]
        source, truth, pairs, held, identity = prepare_fold(bank, archive, fold, config, refs, short_net, rows)
        plan = schedule(pairs, seed + fold, STEPS[-1])
        registries.append(pairs.assign(fold=fold))
        order = pd.DataFrame(dict(step=np.repeat(np.arange(1, STEPS[-1] + 1), plan.shape[1]),
                                  rank=np.tile(np.arange(plan.shape[1]), STEPS[-1]),
                                  slot=plan.flatten(), fold=fold))
        draws.append(order)
        for panel, data, points in held:
            for name, p in {**points, BASE: data.anchor,
                            **{k: panel.references[k] for k in COMPETITORS if k in panel.references}}.items():
                records(stats, panel, fold, name, 0, seed, p.cpu())
        for label, ids in (("piv", slice(0, len(pairs))), ("cfd", slice(len(pairs), None))):
            train_risk.append(pairs[["file", "group", "boundary", "rate"]].assign(
                medium=label, fold=fold, arm=BASE, step=0,
                mse=(source.anchor[ids] - truth[ids]).square().mean((1, 2, 3, 4)).cpu().numpy()))
        for arm in ARMS:
            dest = out / str(fold) / arm
            fit(dest, source, truth, held, plan, arm, seed, sha_file(definition))
            fit_hashes[f"{fold}/{arm}"] = sha_file(dest / "receipt.json")
            for checkpoint in STEPS:
                model = restore(dest, checkpoint)
                for panel, data, _ in held:
                    evaluate(panel, data, model, arm, checkpoint, seed, fold, stats, action)
                estimate, _ = predict(model, source, arm)
                mse = (estimate - truth).square().mean((1, 2, 3, 4)).cpu().numpy()
                for label, ids in (("piv", slice(0, len(pairs))), ("cfd", slice(len(pairs), None))):
                    train_risk.append(pairs[["file", "group", "boundary", "rate"]].assign(
                        medium=label, fold=fold, arm=arm, step=checkpoint, mse=mse[ids]))
                if checkpoint == STEPS[-1]:
                    ms = runtime(model, held[0][1], arm)
                    times.append(dict(arm=arm, fold=fold, seed=seed, head_ms_batch_1=ms))
        print(f"Fold {fold}: {len(pairs)} paired source slots, {len(held)} held scopes, "
              f"{perf_counter() - start:.1f}s, fixed numerical anchor {identity['orthogonal'][:10]}.", flush=True)
    raw = with_columns(pd.DataFrame(stats))
    old = checked(ROOT / "direction_audit", "physical_replay.csv.gz")
    for name in ("issued_experts", "span_anchor", "orthogonal_recurrent", "frozen_inverse", "native"):
        anchor_parity(raw, old, name, name)
    raw.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(action, ignore_index=True).to_csv(out / "signed_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(registries, ignore_index=True).to_csv(out / "source_pairs.csv", index=False)
    pd.concat(draws, ignore_index=True).to_csv(out / "draws.csv.gz", index=False, compression=GZIP)
    pd.concat(train_risk, ignore_index=True).to_csv(out / "source_mse.csv", index=False)
    pd.DataFrame(times).to_csv(out / "runtime.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(definition), fits=fit_hashes, seed=seed,
                 updates=len(fit_hashes) * STEPS[-1], new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed)
