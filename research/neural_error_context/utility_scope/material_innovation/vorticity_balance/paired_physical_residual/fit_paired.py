"""Train a single-window corrector with a supervised shared-clock loss."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import Response, UNIT, stack
from fit_episode import FITS, assemble, infer, load, observed_validation, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from paired_windows import common_motion, common_values
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ARMS = ("paired_independent", "paired_aligned", "paired_spatial_shift")
STEPS = (240, 480)
RHO = .5


def risk_terms(error, arm):
    fast = common_motion(error[0::2, :, 1::2])
    slow = common_motion(error[1::2, :, :10])
    if arm == "paired_spatial_shift":
        slow = slow.roll(16, dims=-1)
    individual = error.square().mean()
    cross = (fast * slow).mean()
    return individual, cross


def evaluate(model, held, step):
    rows = []
    for panel, data in held:
        point = data.anchor + infer(model, data, "direct_moment")
        r = (point - panel.data["y"]).square().mean((1, 3, 4))
        mean = pd.DataFrame(r.cpu().numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
        rows.append(dict(step=step, scope=panel.scope, mse=mean.mean(), first=mean.iloc[0],
                         early5=mean.iloc[:5].mean(), late5=mean.iloc[-5:].mean()))
    return rows


def fit(where, source, truth, order, held, arm, seed, proof, smoke):
    if not smoke and (where / "receipt.json").exists():
        assert verify(where)["definition"] == proof
        assert read_json(where / "order.json") == order
        return
    torch.manual_seed(seed)
    net = Response().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    started = perf_counter()
    history, validation = [], []
    for k, batch in enumerate(order, 1):
        d, state, coef = net(*source.view(batch, "direct_moment"))
        point = source.anchor[batch] + d
        error = point - truth[batch]
        score, cross = risk_terms(error, arm)
        component = cross * (0. if arm == "paired_independent" else RHO)
        total = (score + component) / UNIT**2
        assert total > 0
        cosine, ratio = None, None
        if k in (2, 120, 240, 480):
            params = (net.current[0].weight, net.basis.weight)
            g = torch.cat([a.flatten() for a in torch.autograd.grad(score, params, retain_graph=True)])
            h = torch.cat([a.flatten() for a in torch.autograd.grad(component, params, retain_graph=True)])
            cosine = float((g @ h) / (g.norm() * h.norm()).clamp_min(1e-12))
            ratio = float(h.norm() / g.norm().clamp_min(1e-12))
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), .8)
        active = net.basis.weight.grad.norm()
        passive = net.observed[0].weight.grad.norm()
        if k == 1:
            assert torch.equal(point, source.anchor[batch]) and net.decoder[-1].weight.grad.norm() > 0
        if k == 2:
            assert active > 0 and passive > 0 and net.query.weight.grad.norm() > 0
            if arm != "paired_independent":
                assert ratio > 0
        optimizer.step()
        risk = error.square()
        vals = torch.stack((score, risk[:, :, 0].mean(), risk[:, :, :5].mean(), risk[:, :, -5:].mean(),
                            cross, total, d.square().mean(), state.var(), coef.square().mean(), grad, active, passive))
        history.append([k, *vals.detach().cpu().tolist(), cosine, ratio])
        if not smoke and k in STEPS:
            torch.save(net.state_dict(), where / f"step{k}.pt")
        if not smoke and k in (120, *STEPS):
            validation.extend(evaluate(net, held, k))
    if smoke:
        return
    cols = ["step", "mse", "first", "early5", "late5", "dynamic_error_cross", "objective",
            "increment_energy", "state_variance", "coefficient_energy", "global_gradient",
            "basis_gradient", "passive_gradient", "gradient_cosine", "aux_to_mse_gradient_ratio"]
    table = pd.DataFrame(history, columns=cols)
    assert table[cols[:-2]].notna().all().all()
    table.to_csv(where / "train.csv", index=False)
    pd.DataFrame(validation).to_csv(where / "validation.csv", index=False)
    write(where / "order.json", order)
    save_receipt(where, "receipt.json", definition=proof, updates=len(order), seconds=perf_counter()-started,
                 parameters=sum(p.numel() for p in net.parameters()), new_native_denoises=0,
                 new_confirmation_opened=0)


def run(role, seed, smoke):
    torch.backends.cuda.matmul.allow_tf32 = False
    bank, archive = MatchedWindows(), HiddenArchive()
    baseline = FITS / f"{role}_prefix_{seed}_480"
    verify(baseline)
    out = ROOT / "fits" / f"{role}_{seed}"
    note = out / "definition.json"
    identity = dict(code={p: sha_file(ROOT / p) for p in ("PROTOCOL.md", "paired_windows.py", "fit_paired.py")},
                    baseline=sha_file(baseline / "receipt.json"), source=bank.provenance,
                    native=sha_file(RECORD / "receipt.json"), role=role, seed=seed, paired_rho=RHO, arms=list(ARMS))
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)
        if not note.exists():
            write(note, identity)
        assert read_json(note) == identity
    future, signed, short, refs, pairs = [], [], [], {}, []
    for fold, _ in enumerate(FOLDS):
        a, b, targets, matches, _, cutoff, *_ = bank.fold(fold)
        n = len(a.data["rows"])
        ix = matched_ids(matches, n)
        selected = ((a, ix["measured"]), (b, [x-n for x in ix["numerical"]]))
        selected = selected if role == "mixed" else selected[:1]
        anchor, proxy = strategy(role, fold, seed, cutoff)
        train = [assemble(p, ids, archive, anchor, proxy, None) for p, ids in selected]
        train = stack(*train) if len(train) == 2 else train[0]
        truth = torch.cat([p.data["y"][ids] for p, ids in selected])
        meta = pd.concat([p.data["rows"].iloc[ids].assign(medium=i) for i, (p, ids) in enumerate(selected)],
                         ignore_index=True)
        parent = baseline / str(fold) / "direct_moment"
        order = read_json(parent / "order.json")
        ticks = meta[["file", "boundary", "medium"]].to_numpy()
        for row in order:
            assert (ticks[row[0::2]] == ticks[row[1::2]]).all()
            assert meta.rate.iloc[row].tolist() == [1, 2] * 4
        for p, ids in selected:
            a, b = common_values(p.data["y"][ids], p.data["rows"].iloc[ids], exact=True)
            pairs.append(dict(fold=fold, role=role, pairs=len(a)))
        seen = set(tensor_keys(torch.cat([p.data["x"][ids] for p, ids in selected])))
        held = []
        if smoke:
            for arm in ARMS:
                fit(out, train, truth, order[:4], held, arm, seed, None, True)
            print("verified exact matched targets, single-window input and gradient for all arms", flush=True)
            return
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            u = assemble(p, slice(None), archive, anchor, proxy, None)
            held.append((p, u))
            records(future, p, fold, "paired_anchor", 0, seed, u.anchor.cpu())
        for arm in ARMS:
            where = out / str(fold) / arm
            where.mkdir(exist_ok=True, parents=True)
            fit(where, train, truth, order, held, arm, seed, sha_file(note), False)
            refs[f"{fold}/{arm}"] = sha_file(where / "receipt.json")
            for step in STEPS:
                model = load(where, step)
                for p, u in held:
                    d = infer(model, u, "direct_moment").cpu()
                    point = u.anchor.cpu() + d
                    records(future, p, fold, arm, step, seed, point)
                    signed_rows(signed, p, arm, role, fold, seed, step, point, d)
                    if step == STEPS[-1]:
                        m = p.data["rows"][["file", "group", "rate", "boundary"]].to_dict("records")
                        short.extend(observed_validation(model, u, m, p.scope, fold, seed, arm))
            print("locally matched physical target gradient", role, seed, fold, arm, flush=True)
    out_table = with_columns(pd.DataFrame(future))
    key = ["scope", "file", "rate", "boundary", "arm", "checkpoint", "seed"]
    assert not out_table.duplicated(key + ["lead"]).any() and out_table.groupby(key).lead.nunique().eq(20).all()
    out_table.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(signed).to_csv(out / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(short).to_csv(out / "observed_leaveout.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(pairs).to_csv(out / "exact_training_pairs.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(note), fits=refs, updates=len(refs)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("mixed", "measured"), default="mixed")
    parser.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure()
    run(args.role, args.seed, args.smoke)
