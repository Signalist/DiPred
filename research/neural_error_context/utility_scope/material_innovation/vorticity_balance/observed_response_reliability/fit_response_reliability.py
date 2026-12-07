"""Train matched observed-response readouts on complete 20-frame physical risk."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, build_inputs
from fit_episode import FITS, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import clocks
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from regime_data import HISTORY
from response_reliability import (ARMS, ResponseInputs, ResponseReliability, evidence,
                                  local_response, propagate)
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
STEPS = (240, 480)


@torch.no_grad()
def assemble(panel, ids, archive, point, proxy):
    x, rates = clocks(panel, ids)
    refs = panel.data["refs"]
    stages, _ = archive.lookup(x)
    episode = build_inputs(x, rates, point(panel, ids), refs["native"][ids],
                           refs[HISTORY][ids], stages, proxy)
    return ResponseInputs.from_episode(episode)


def check(inputs, ids):
    current, support, observed, e = inputs.view(ids, ARMS[0])
    pred = inputs.predicted[ids]
    raw = observed.movedim(-1, 3).flatten(2, 3).clone()
    raw[:, :, 1] += .13
    _, replaced, base = local_response(raw)
    torch.testing.assert_close(replaced[:, :, 0], pred[:, :, 0], rtol=0, atol=0)
    torch.testing.assert_close(base[:, (0, 2, 3, 4), 0], inputs.base[ids][:, (0, 2, 3, 4), 0],
                               rtol=0, atol=0)
    g = inputs.base[ids]
    wrong = evidence(observed, pred, g, "response_rotated")
    unsigned = evidence(observed, pred, g, "response_absolute")
    torch.testing.assert_close(wrong[:, :5], e[:, :5], rtol=0, atol=0)
    torch.testing.assert_close(unsigned[:, 5], e[:, 5].abs(), rtol=0, atol=0)
    assert (wrong[:, 5] - e[:, 5]).abs().max() > .1
    assert current.shape[1:] == (16, 20, 8, 16) and support.shape[1:] == (12, 6, 8, 16)
    field = current[:, :2, :, :2, :2].double()
    gate = torch.full_like(field, .62)
    torch.testing.assert_close(propagate(field, gate, ARMS[0]),
                               propagate(field, gate, "response_parallel"), atol=1e-14, rtol=1e-14)
    changed = gate.clone()
    changed[:, :, 2:4] = .11
    assert (propagate(field, changed, ARMS[0]) - propagate(field, changed, "response_parallel")).abs().max() > 0


@torch.inference_mode()
def predict(net, x, arm, reset=False):
    packets = [net(*x.view(i, arm), arm, reset=reset)
               for i in torch.arange(len(x)).split(8)]
    return tuple(torch.cat([packet[j].cpu() for packet in packets]) for j in range(4))


def restore(path, step):
    state = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][state.name] == sha_file(state)
    model = ResponseReliability().cuda().eval()
    model.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    return model


def train(path, source, target, order, held, mode, seed, definition, smoke):
    if not smoke and (path / "receipt.json").exists():
        assert verify(path)["definition"] == definition
        assert read_json(path / "order.json") == order
        return
    if not smoke:
        path.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    net = ResponseReliability().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    start = perf_counter()
    rows, validation = [], []
    for step, ids in enumerate(order, 1):
        delta, state, weight, gate = net(*source.view(ids, mode), mode)
        point = source.anchor[ids] + delta
        risk = (point - target[ids]).square()
        opt.zero_grad(set_to_none=True)
        (risk.mean() / UNIT**2).backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), .8)
        branches = [layer.weight.grad.norm() for layer in
                    (net.visible[0], net.quality[0], net.content[0], net.gate)]
        if step == 1:
            assert torch.equal(point, source.anchor[ids]) and net.decode[-1].weight.grad.norm() > 0
        if step == 2:
            assert all(v > 0 for v in branches)
        opt.step()
        entropy = -(weight * weight.clamp_min(1e-8).log()).sum(2).mean()
        record = (risk.mean(), risk[:, :, 0].mean(), risk[:, :, :5].mean(), risk[:, :, -5:].mean(),
                  delta.square().mean(), state.var(), entropy, gate.mean(), grad, *branches)
        rows.append([step, *torch.stack(record).detach().cpu().tolist()])
        if step in (120, *STEPS) and not smoke:
            if step in STEPS:
                torch.save(net.state_dict(), path / f"step{step}.pt")
            for p, x in held:
                fixed = x.anchor.cpu()
                err = fixed + predict(net, x, mode)[0] - p.data["y"].cpu()
                r = pd.DataFrame(err.square().mean((1, 3, 4)).numpy())
                r = r.groupby(p.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step, p.scope, r.mean(), r.iloc[0], r.iloc[:5].mean(), r.iloc[-5:].mean()])
    stats = pd.DataFrame(rows, columns=("step", "mse", "first", "early5", "late5", "energy", "state_var",
                                        "attention_entropy", "gate", "gradient", "current_grad",
                                        "confidence_grad", "support_grad", "gate_grad"))
    assert stats.notna().all().all()
    if not smoke:
        stats.to_csv(path / "train.csv", index=False)
        cols = ("step", "scope", "mse", "first", "early5", "late5")
        pd.DataFrame(validation, columns=cols).to_csv(path / "validation.csv", index=False)
        write(path / "order.json", order)
        save_receipt(path, "receipt.json", definition=definition, updates=len(order),
                     sample_indices=sum(len(i) for i in order), seconds=perf_counter()-start,
                     parameters=sum(p.numel() for p in net.parameters()), new_native_denoises=0,
                     new_confirmation_opened=0)


def paired_inputs(p, x):
    metadata = p.data["rows"].reset_index(drop=True)
    pairs = metadata.reset_index().pivot(index=["file", "boundary"], columns="rate", values="index").dropna()
    if pairs.empty:
        return 0, 0.
    near, far = (pairs[k].astype(int).tolist() for k in (1, 2))
    a, b = x.base[near], x.base[far]
    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    a, b = x.predicted[near], x.predicted[far]
    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    return len(pairs), (a-b).abs().max().item()


def run(role, seed, smoke):
    torch.backends.cuda.matmul.allow_tf32 = False
    bank, archive = MatchedWindows(), HiddenArchive()
    base = FITS / f"{role}_prefix_{seed}_480"
    out = ROOT / "fits" / f"{role}_{seed}"
    ident = dict(code={k: sha_file(ROOT / k) for k in ("fit_response_reliability.py",
                                                       "response_reliability.py", "PROTOCOL.md")},
                 source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                 anchor=sha_file(base / "receipt.json"), role=role, seed=seed, arms=list(ARMS))
    note = out / "definition.json"
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)
        if not note.exists():
            write(note, ident)
        assert read_json(note) == ident
    rows, signed, clock, activity, files, fits = [], [], [], [], [], {}
    for fold in range(len(FOLDS)):
        a, b, panels, matches, _, cutoff, *_ = bank.fold(fold)
        n = len(a.data["rows"])
        take = matched_ids(matches, n)
        selected = [(a, take["measured"]), (b, [i-n for i in take["numerical"]])]
        ordered_roster = selected if role == "mixed" else selected[:1]
        anchor, proxy = strategy(role, fold, seed, cutoff)
        inputs = ResponseInputs.merge(*(assemble(p, ids, archive, anchor, proxy) for p, ids in ordered_roster))
        y = torch.cat([p.data["y"][ids] for p, ids in ordered_roster])
        order_path = base / str(fold) / "direct_moment" / "order.json"
        order = read_json(order_path)
        assert min(min(i) for i in order) >= 0 and max(max(i) for i in order) < len(inputs)
        if smoke:
            check(inputs, order[0])
            for arm in ARMS:
                train(out, inputs, y, order[:4], [], arm, seed, None, True)
            print("Observed holdout independence, exact constant-gate equivalence and live physical gradients.", flush=True)
            return
        held = []
        from_fit = {item for p, ix in ordered_roster for item in tensor_keys(p.data["x"][ix])}
        for p, ix in ordered_roster:
            files.extend(dict(**m, fold=fold, partition="fit", panel=p.scope, order=sha_file(order_path))
                         for m in p.data["rows"].iloc[ix][["file","group","boundary","rate"]].to_dict("records"))
        for p in panels:
            assert from_fit.isdisjoint(tensor_keys(p.data["x"]))
            x = assemble(p, slice(None), archive, anchor, proxy)
            held.append((p, x))
            records(rows, p, fold, "response_anchor", 0, seed, x.anchor.cpu())
            count, rms = paired_inputs(p, x)
            clock.append(dict(scope=p.scope, fold=fold, matched_pairs=count, max_error_normalized=rms))
        for arm in ARMS:
            dst = out / str(fold) / arm
            train(dst, inputs, y, order, held, arm, seed, sha_file(note), False)
            fits[f"{fold}/{arm}"] = sha_file(dst / "receipt.json")
            for step in STEPS:
                net = restore(dst, step)
                for p, x in held:
                    d, z, attention, gate = predict(net, x, arm)
                    point = x.anchor.cpu() + d
                    records(rows, p, fold, arm, step, seed, point)
                    signed_rows(signed, p, arm, role, fold, seed, step, point, d)
                    if arm == "response_signed" and step == STEPS[-1]:
                        off = predict(net, x, arm, reset=True)[0]
                        assert torch.equal(off[:, :, 0], d[:, :, 0])
                        deactivated = x.anchor.cpu() + off
                        records(rows, p, fold, "response_reset", step, seed, deactivated)
                        signed_rows(signed, p, "response_reset", role, fold, seed, step, deactivated, off)
                    if step == STEPS[-1]:
                        entropy = -(attention * attention.clamp_min(1e-8).log()).sum(2).mean((2,3))
                        scales = torch.stack((entropy, gate.mean((1,3,4)), z.square().mean((1,3,4))), dim=2)
                        for m, track in zip(p.data["rows"][["file","group","boundary","rate"]].to_dict("records"),
                                            scales.tolist()):
                            activity.extend(dict(**m, scope=p.scope, fold=fold, arm=arm, seed=seed, lead=j,
                                                 entropy=v[0], gate=v[1], state_energy=v[2])
                                            for j,v in enumerate(track,1))
            print("Complete known-past confidence fit", role, seed, fold, arm, flush=True)
    df = with_columns(pd.DataFrame(rows))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not df.duplicated(key+["lead"]).any() and df.groupby(key).lead.nunique().eq(20).all()
    df.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(signed).to_csv(out / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(activity).to_csv(out / "state_activity.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(clock).to_csv(out / "common_clock.csv", index=False)
    pd.DataFrame(files).to_csv(out / "training_roster.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(note), fits=fits, updates=len(fits)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", default="measured", choices=("measured", "mixed"))
    cli.add_argument("--seed", default=42, type=int, choices=(42, 7, 109))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.role == "mixed" and args.seed != 42:
        cli.error("The matched mixed anchor is only registered at seed 42.")
    configure()
    run(args.role, args.seed, args.smoke)
