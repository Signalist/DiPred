"""Train a matched learned readout after the exact held pure-history/DiPred blend."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from audit_remaining_directions import remove
from data_band import MatchedWindows
from edge_state import ARMS, EdgeState, expand, flatten_tiles, packet, physical_control, predict, restore_tiles
from episode_model import UNIT, coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import BASE, PREVIOUS, ROOT, blend, weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive, tensor_keys
from medium_matching import matched_ids
from physical_fields import KEYS, SCOPES
from prepare_prefix_direction import common_observed
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "fits"
STEPS = (120, 240)
MONITOR = ("mse", "first", "early5", "late5")
BASELINES = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical", "strong_state_history")


def losses(field, y):
    e = (field - y).square()
    return e.mean(), e[:, :, 0].mean(), e[:, :, :5].mean(), e[:, :, -5:].mean()


@torch.no_grad()
def training_inputs(bank, fold, archive, training, target, numerical, coeffs, short):
    a, b, _, match, *_ = bank.fold(fold)
    idx = matched_ids(match, len(a.data["rows"]))
    selections = ((a, idx["measured"], "piv"), (b, [j - len(a.data["rows"]) for j in idx["numerical"]], "cfd"))
    past, native, history, rows = [], [], [], []
    for panel, picks, medium in selections:
        past.append(panel.data["x"][picks])
        native.append(panel.data["refs"]["native"][picks])
        history.append(panel.data["refs"][HISTORY][picks])
        rows.append(panel.data["rows"].iloc[picks][KEYS[:-1]].assign(medium=medium, fold=fold))
    x, z, h = map(torch.cat, (past, native, history))
    meta = pd.concat(rows, ignore_index=True)
    rate = x.new_tensor(meta.rate.to_numpy())
    data = training.base.fine.data
    assert torch.equal(common_observed(x, rate), data.past) and torch.equal(z, data.native)
    assert torch.equal(torch.cat([panel.data["y"][ids] for panel, ids, _ in selections]), target)
    is_piv = torch.as_tensor(meta.medium.eq("piv").to_numpy(), device=x.device)
    expert = data.centers[:, 0] + training.action
    p = torch.where(is_piv[:, None, None, None, None], expert, numerical)
    fixed = blend(coeffs, h, p, meta)
    features = packet(x, z, h, p, fixed, rate, archive.lookup(x), short)
    return features, meta.assign(input_sha256=tensor_keys(x))


@torch.no_grad()
def evaluation_inputs(panel, item, epoch, p, coeffs, archive, short):
    x = panel.data["x"]
    z, h = (panel.data["refs"][key] for key in ("native", HISTORY))
    medium = "piv" if panel.scope == SCOPES[0] else "cfd"
    meta = panel.data["rows"][KEYS[:-1]].reset_index(drop=True).assign(fold=epoch, medium=medium)
    fixed = blend(coeffs, h, p, meta)
    rate = x.new_tensor(meta.rate.to_numpy())
    package = packet(x, z, h, p, fixed, rate, archive.lookup(x), short)
    candidates = dict(pure_history=h, dipred_expert=p, frozen_inverse=item.base.fine.data.centers[:, 0])
    return package, candidates, meta.assign(scope=panel.scope, input_sha256=tensor_keys(x))


@torch.no_grad()
def capacity(data, y):
    e = y - data.anchor
    low = coarse(e)
    vector = flatten_tiles(low)
    dirs = [a.reshape(-1, 40) for a in data.chart]
    projected = restore_tiles(remove(vector, dirs), low)
    oracle = expand(projected)
    dims = (1, 2, 3, 4)
    gain = e.square().mean(dims) - (e - oracle).square().mean(dims)
    torch.testing.assert_close(gain, projected.square().mean(dims), rtol=5e-5, atol=5e-9)
    assert gain.min() >= 0
    return dict(reference_mse=e.square().mean(dims).cpu().numpy(),
                coarse_error=low.square().mean(dims).cpu().numpy(),
                projected_gain=gain.cpu().numpy())


def smoke(source, residual, ids):
    stage = source.clean[ids]
    norm = source.strength[ids].unsqueeze(3).expand(-1, -1, -1, 20, -1, -1)
    phys = physical_control(stage, source.strength[ids])
    torch.testing.assert_close(phys.norm(dim=1, keepdim=True), norm, rtol=5e-6, atol=2e-8)
    compare = capacity(source, residual)
    assert np.isfinite(compare["projected_gain"]).all()


def fit(output, source, truth, order, held, arm, seed, definition):
    if (output / "receipt.json").exists():
        assert verify(output)["definition"] == definition
        return
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = EdgeState().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, scores = [], []
    started = perf_counter()
    for step, slots in enumerate(order, 1):
        ids = torch.as_tensor(slots, device=truth.device)
        point, delta, stage, support = model(source, ids, arm)
        error = losses(point, truth[ids])
        opt.zero_grad(set_to_none=True)
        (error[0] / UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        parts = (model.decode[-1], model.query[0], model.stage[0], model.support_key, model.support_value[0])
        grads = [v.weight.grad.norm() for v in parts]
        if step == 1:
            assert torch.equal(point, source.anchor[ids]) and bool(grads[0] > 0)
        if step == 2:
            assert min(grads) > 0, (arm, grads)
        opt.step()
        values = (*error, delta.square().mean(), stage.var(), support.var(), gradient, *grads)
        trace.append([step, perf_counter() - started, *torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(), output / f"step{step}.pt")
        if step % 40 == 0:
            for panel, item, _ in held:
                issued, _ = predict(model, item, arm)
                points = (issued - panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                mean = pd.DataFrame(points).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                scores.append([step, panel.scope, mean.mean(), mean.iloc[0],
                               mean.iloc[:5].mean(), mean.iloc[-5:].mean()])
    columns = ["step", "second", *MONITOR, "action_energy", "stage_variance", "support_variance", "gradient",
               "head_grad", "query_grad", "latent_grad", "support_key_grad", "support_value_grad"]
    assert np.isfinite(trace).all()
    pd.DataFrame(trace, columns=columns).to_csv(output / "train.csv", index=False)
    pd.DataFrame(scores, columns=["step", "scope", *MONITOR]).to_csv(output / "validation.csv", index=False)
    save_receipt(output, "receipt.json", definition=definition, arm=arm, seed=seed,
                 parameters=sum(p.numel() for p in model.parameters()), examples=sum(map(len, order)),
                 distinct_windows=len(np.unique(order)), updates=len(order), new_native_denoises=0)


def load(output, step):
    file = output / f"step{step}.pt"
    assert sha_file(file) == verify(output)["products"][file.name]
    model = EdgeState().cuda().eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model


def source_records(meta, point, truth, fixed, arm, step):
    y, e, d = truth, truth - fixed, point - fixed
    dims = (1, 2, 3, 4)
    return meta.assign(arm=arm, checkpoint=step,
                       mse=(y - point).square().mean(dims).cpu().numpy(),
                       twice_alignment=(2 * e * d).mean(dims).cpu().numpy(),
                       energy=d.square().mean(dims).cpu().numpy())


def run(seed):
    output = OUT / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, expert, auxiliary_receipt = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    frozen, references = reference_receipts()
    previous = checked(PREVIOUS, "physical_leads.csv.gz")
    previous_source = checked(PREVIOUS, "source_cross_terms.csv.gz")
    coeffs = weights()
    names = ("fit_edges.py", "edge_state.py", "frozen_blend.py", "PROTOCOL.md")
    design = dict(data=bank.provenance, stages=sha_file(RECORD / "receipt.json"), anchors=references,
                  blend=sha_file(PREVIOUS / "receipt.json"), short=sha_file(AUX / "receipt.json"),
                  schedule=sha_file(COVERAGE / "receipt.json"), seed=seed, arms=list(ARMS), steps=list(STEPS),
                  code={name: sha_file(ROOT / name) for name in names})
    spec = output / "definition.json"
    if not spec.exists():
        write(spec, design)
    assert read_json(spec) == design
    raw, alignment, roster, train_scores, bounds, fits, draws = [], [], [], [], [], {}, []
    for fold in range(len(FOLDS)):
        started = perf_counter()
        item, target, order, work = batches(bank, archive, fold, coverage, basis, expert)
        anchor = FrozenReference(fold, frozen)
        short = auxiliary(fold, auxiliary_receipt)["forward"]
        _, numerical = anchor.replay(item)
        source, source_meta = training_inputs(bank, fold, archive, item, target, numerical, coeffs, short)
        keys = [*KEYS, "medium"]
        prior = previous_source[previous_source.fold.eq(fold)][keys].reset_index(drop=True)
        pd.testing.assert_frame_equal(source_meta[keys], prior)
        num_order = order[:STEPS[-1]]
        smoke(source, target, torch.as_tensor(num_order[0], device=target.device))
        assert set(source_meta.group).isdisjoint(FOLDS[fold])
        scores = source_records(source_meta, source.anchor, target, source.anchor, BASE, 0)
        train_scores.append(scores)
        roster.append(source_meta.assign(split="source"))
        draws.append(pd.DataFrame(num_order).rename_axis("index").stack().rename("slot").reset_index().assign(fold=fold))
        held = []
        for panel, item, p in work:
            if panel.scope not in SCOPES:
                continue
            point = p if panel.scope == SCOPES[0] else anchor.replay(item)[1]
            data, refs, meta = evaluation_inputs(panel, item, fold, point, coeffs, archive, short)
            assert set(meta.input_sha256).isdisjoint(source_meta.input_sha256)
            assert set(meta.file).isdisjoint(source_meta.file)
            held.append((panel, data, refs))
            roster.append(meta.assign(split="held"))
            bounds.append(meta.assign(**capacity(data, panel.data["y"])))
            defaults = {k: panel.references[k] for k in BASELINES if k in panel.references}
            for k, value in {**refs, **defaults, BASE: data.anchor}.items():
                records(raw, panel, fold, k, 0, seed, value.cpu())
        for arm in ARMS:
            filename = f"{fold}/{arm}"
            folder = output / filename
            fit(folder, source, target, num_order, held, arm, seed, sha_file(spec))
            fits[filename] = sha_file(folder / "receipt.json")
            for step in STEPS:
                model = load(folder, step)
                for panel, view, _ in held:
                    p, d = predict(model, view, arm)
                    records(raw, panel, fold, arm, step, seed, p.cpu())
                    if step == STEPS[-1]:
                        diagnostics(alignment, panel, arm, fold, panel.data["y"] - view.anchor, d)
                guess, _ = predict(model, source, arm)
                train_scores.append(source_records(source_meta, guess, target, source.anchor, arm, step))
            print(f"Fold {fold}, {arm}: {len(source)} authorized windows, "
                  f"{perf_counter() - started:.1f} seconds elapsed.", flush=True)
        del source, held, item, work, numerical
    lead = with_columns(pd.DataFrame(raw))
    anchor_parity(lead, previous, BASE, "source_medium")
    anchor_parity(lead, previous, "pure_history", "pure_history")
    anchor_parity(lead, previous, "dipred_expert", "strong_frozen")
    lead.to_csv(output / "physical_leads.csv.gz", index=False, compression=GZIP)
    for data, name in ((alignment, "actions"), (roster, "roster"), (train_scores, "source_scores"),
                       (bounds, "capacity"), (draws, "draws")):
        pd.concat(data, ignore_index=True).to_csv(output / f"{name}.csv.gz", index=False, compression=GZIP)
    save_receipt(output, "receipt.json", definition=sha_file(spec), fits=fits, seed=seed,
                 updates=len(fits) * STEPS[-1], new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    a = p.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(a.seed)
