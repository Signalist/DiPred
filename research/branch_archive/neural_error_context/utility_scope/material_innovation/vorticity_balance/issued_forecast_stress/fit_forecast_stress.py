"""Train forecast-response controls on held-original 20-frame physical risk."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from crossfit_native_coefficients import ROOT as NESTED, divided, xpart
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PRIOR, forward as point_forward, load, observed_motion
from fit_patch import clocks
from fit_response_reliability import assemble
from forecast_stress import clock_delta, forward, pairs, phase_delta, predict, with_fields, SHIFT
from hidden_cache import RECORD, HiddenArchive, tensor_keys
from medium_matching import matched_ids
from regime_data import HISTORY
from response_reliability import ResponseInputs, ResponseReliability
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ARMS = ("clean", "matched", "shifted", "motion", "no_native_query")
VIEWS = ("real", "clock_swap", "phase_shift")
STEPS = (240, 480, 960)


@torch.no_grad()
def direct(net, profile):
    return profile.anchor + torch.cat([
        point_forward(net, (profile, profile), ids, "pair_mse")[0]
        for ids in torch.arange(len(profile)).split(8)
    ])


def source_point(profile, meta, fold, fixed, role):
    if role == "mixed":
        return direct(fixed, profile)
    nested = read_json(NESTED / "crossfit" / "receipt.json")
    point = torch.full_like(profile.anchor, torch.nan)
    for k, groups in enumerate(divided(meta)):
        mask = meta.group.isin(groups)
        assert set(meta[mask].file).isdisjoint(meta[~mask].file)
        path = NESTED / "crossfit" / str(fold) / str(k)
        assert sha_file(path / "receipt.json") == nested["fits"][f"{fold}/{k}"]
        rows = np.flatnonzero(mask.to_numpy()).tolist()
        point[rows] = direct(load(path, 960), xpart(profile, rows))
    assert point.isfinite().all()
    return point


@torch.no_grad()
def exposed(panel, ids, profile, point, *, source=False):
    x, rate = clocks(panel, ids)
    meta = panel.data["rows"].iloc[ids]
    b, h = (panel.data["refs"][key][ids] for key in ("native", HISTORY))
    fast, slow = pairs(meta)
    assert len(fast) == len(slow) > 0
    if source:
        assert len(fast) * 2 == len(x)
    # The target audit does not construct any model feature or perturbation.
    y = panel.data["y"][ids]
    assert torch.equal(y[fast, :, 1::2], y[slow, :, :10])
    da, db = (clock_delta(q, h, fast, slow) for q in (point, b))
    data = {"real": with_fields(profile, x, rate, point, b, h),
            "clock_swap": with_fields(profile, x, rate, point + da, b + db, h)}
    if source:
        roll_a, roll_b = (q.roll(SHIFT, dims=-1) for q in (da, db))
        for original, rolled in ((da, roll_a), (db, roll_b)):
            torch.testing.assert_close(original.square().mean((1, 3, 4)),
                                       rolled.square().mean((1, 3, 4)), rtol=2e-6, atol=1e-11)
        data["shifted"] = with_fields(profile, x, rate, point + roll_a, b + roll_b, h)
        for name in ("real", "clock_swap"):
            data[name + "_motion"] = observed_motion(panel, ids, data[name])
    else:
        data["phase_shift"] = with_fields(profile, x, rate, point + phase_delta(point, h),
                                          b + phase_delta(b, h), h)
    per_row = torch.stack((da.square().mean((1, 2, 3, 4)), db.square().mean((1, 2, 3, 4))), dim=1)
    terms = meta[["file", "group", "boundary", "rate"]].copy()
    terms[["stress_point_energy", "stress_native_energy"]] = per_row.cpu().numpy()
    terms["paired_window"] = np.isin(np.arange(len(x)), fast + slow)
    return data, terms


def registered_batches(order, meta, seed):
    rng = np.random.default_rng(seed)
    result = []
    for ids in order:
        front, back = pairs(meta.iloc[ids])
        assert len(front) * 2 == len(ids) and len(front) % 2 == 0
        chosen = rng.choice(len(front), size=len(front) // 2, replace=False)
        use = set(np.array(front)[chosen]) | set(np.array(back)[chosen])
        result.append([i + len(meta) if j in use else i for j, i in enumerate(ids)])
    return result


def train(path, source, y, batches, held, arm, seed, identity, smoke):
    if not smoke and (path / "receipt.json").exists():
        receipt = verify(path)
        assert receipt["definition"] == identity and receipt["arm"] == arm
        return
    real = "real_motion" if arm == "motion" else "real"
    stress = {"clean": real, "shifted": "shifted", "motion": "clock_swap_motion"}.get(arm, "clock_swap")
    data = ResponseInputs.merge(source[real], source[stress])
    labels = torch.cat((y, y))
    torch.manual_seed(seed)
    net = ResponseReliability().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    trace, validation = [], []
    start = perf_counter()
    if not smoke:
        path.mkdir(parents=True, exist_ok=True)
    for step, ids in enumerate(batches, 1):
        delta, state, attn, gate = forward(net, data, ids, arm)
        anchor = data.anchor[ids]
        point = anchor + delta
        err = (point - labels[ids]).square()
        selected = [i for i, j in enumerate(ids) if j >= len(y)]
        intact = [i for i, j in enumerate(ids) if j < len(y)]
        optimizer.zero_grad(set_to_none=True)
        (err.mean() / UNIT ** 2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        flow = [layer.weight.grad.norm() for layer in (net.visible[0], net.content[0], net.state[0], net.decode[-1])]
        if step == 1:
            assert torch.equal(point, anchor) and flow[-1] > 0
        if step == 2:
            assert all(g > 0 for g in flow)
        optimizer.step()
        summary = (err.mean(), err[:, :, 0].mean(), err[:, :, :5].mean(), err[:, :, -5:].mean(),
                   err[intact].mean(), err[selected].mean(), delta.square().mean(), state.var(),
                   attn.max(dim=2).values.mean(), gate.mean(), norm, *flow)
        trace.append([step, perf_counter() - start, *torch.stack(summary).detach().cpu().tolist()])
        if step in STEPS and not smoke:
            torch.save(net.state_dict(), path / f"step{step}.pt")
            for panel, views in held:
                ids = slice(None)
                for view, profile in views.items():
                    p = observed_motion(panel, ids, profile) if arm == "motion" else profile
                    with torch.no_grad():
                        risk = (p.anchor + predict(net, p, arm) - panel.data["y"]).square().mean((1, 3, 4))
                    lead = pd.DataFrame(risk.cpu().numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                    validation.append([step, panel.scope, view, lead.mean(), lead.iloc[0],
                                       lead.iloc[:5].mean(), lead.iloc[-5:].mean()])
    df = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5",
                                      "intact_mse", "selected_mse", "energy", "state_var", "max_attention",
                                      "gate", "gradient", "current_grad", "support_grad", "state_grad", "decoder_grad"))
    assert np.isfinite(df.to_numpy()).all()
    if not smoke:
        df.to_csv(path / "train.csv", index=False)
        pd.DataFrame(validation, columns=("step", "scope", "view", "mse", "first", "early5", "late5")).to_csv(
            path / "validation.csv", index=False
        )
        save_receipt(path, "receipt.json", arm=arm, definition=identity, updates=len(batches),
                     sample_indices=sum(map(len, batches)), seconds=perf_counter() - start,
                     parameters=sum(p.numel() for p in net.parameters()),
                     new_native_denoises=0, new_confirmation_opened=0)


def add_rows_leads(leads, view, panel, fold, arm, step, seed, point):
    records(leads[view], panel, fold, arm, step, seed, point.cpu())


def run(role, seed, smoke, limit):
    bank, archive = MatchedWindows(), HiddenArchive()
    prior = PRIOR / "fits" / f"{role}_42"
    dependency = FITS / f"{role}_prefix_42_480"
    root = ROOT / "fits" / f"{role}_{seed}_{limit}"
    identity = dict(code={k: sha_file(ROOT / k) for k in ("fit_forecast_stress.py", "forecast_stress.py", "PROTOCOL.md")},
                    data=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                    anchor=sha_file(dependency / "receipt.json"), direct=sha_file(prior / "receipt.json"),
                    nested=sha_file(NESTED / "crossfit" / "receipt.json") if role == "measured" else None,
                    role=role, seed=seed, modes=list(ARMS), views=list(VIEWS), steps=limit)
    if not smoke:
        root.mkdir(exist_ok=True, parents=True)
        if not (root / "definition.json").exists():
            write(root / "definition.json", identity)
        assert read_json(root / "definition.json") == identity
    leads = {view: [] for view in VIEWS}
    actions, labelled, enrolment, receipts = [], [], [], {}
    for fold in range(len(FOLDS)):
        a, b, targets, matches, _, cutoff, *_ = bank.fold(fold)
        n = len(a.data["rows"])
        ids = matched_ids(matches, n)
        source = [(a, ids["measured"])]
        if role == "mixed":
            source.append((b, [i - n for i in ids["numerical"]]))
        base, proxy = strategy(role, fold, 42, cutoff)
        point_path = prior / str(fold) / "pair_mse"
        assert sha_file(point_path / "receipt.json") == read_json(prior / "receipt.json")["fits"][f"{fold}/pair_mse"]
        fixed = load(point_path, 960)
        packets, metadata, y = [], [], []
        for p, pick in source:
            z = assemble(p, pick, archive, base, proxy)
            meta = p.data["rows"].iloc[pick]
            point = source_point(z, meta, fold, fixed, role)
            example, tags = exposed(p, pick, z, point, source=True)
            packets.append(example)
            metadata.append(meta.assign(medium=p.scope))
            y.append(p.data["y"][pick])
            enrolment.append(tags.assign(scope=p.scope, fold=fold, roster="source"))
        src = {name: ResponseInputs.merge(*(p[name] for p in packets)) for name in packets[0]}
        y = torch.cat(y)
        metadata = pd.concat(metadata, ignore_index=True)
        order = read_json(dependency / str(fold) / "direct_moment" / "order.json")
        assert len(order) == 480
        batches = registered_batches((order + order)[:limit], metadata, 7907 + seed + fold)
        if smoke:
            for arm in ARMS:
                train(root, src, y, batches[:10], [], arm, seed, None, True)
            print(f"Initial equality and live state gradients verified for {len(ARMS)} arms.", flush=True)
            return
        write(root / f"batch_{fold}.json", batches)
        seen = {key for p, ids in source for key in tensor_keys(p.data["x"][ids])}
        held = []
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            ids = slice(None)
            z = assemble(p, ids, archive, base, proxy)
            views, tags = exposed(p, ids, z, direct(fixed, z))
            held.append((p, views))
            h = p.data["refs"][HISTORY]
            b = p.data["refs"]["native"]
            y_hold = p.data["y"]
            outcome = {k: (v - y_hold).square().mean((1, 2, 3, 4)).cpu().numpy()
                       for k, v in (("native_mse", b), ("history_mse", h), ("real_direct_mse", views["real"].anchor))}
            labelled.append(tags.assign(**outcome, scope=p.scope, fold=fold, seed=seed))
            enrolment.append(tags.assign(scope=p.scope, fold=fold, roster="held"))
            for view, profile in views.items():
                add_rows_leads(leads, view, p, fold, "frozen_direct", 0, seed, profile.anchor)
                add_rows_leads(leads, view, p, fold, "strict_history", 0, seed, h)
            add_rows_leads(leads, "real", p, fold, "native", 0, seed, b)
        for arm in ARMS:
            dest = root / str(fold) / arm
            train(dest, src, y, batches, held, arm, seed, sha_file(root / "definition.json"), False)
            receipts[f"{fold}/{arm}"] = sha_file(dest / "receipt.json")
            for step in (s for s in STEPS if s <= limit):
                net = load(dest, step)
                for p, views in held:
                    for view, profile in views.items():
                        if arm == "motion":
                            profile = observed_motion(p, slice(None), profile)
                        delta = predict(net, profile, arm)
                        point = profile.anchor + delta
                        add_rows_leads(leads, view, p, fold, arm, step, seed, point)
                        if step == limit:
                            signed_rows(actions, p, arm, view, fold, seed, step, point.cpu(), delta.cpu())
                        if arm == "matched":
                            changed = predict(net, profile, "matched_query_replaced")
                            add_rows_leads(leads, view, p, fold, "matched_query_replaced", step, seed,
                                           profile.anchor + changed)
            print(f"{role} seed {seed} fold {fold} {arm} finished", flush=True)
    keys = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    for view, rows in leads.items():
        data = with_columns(pd.DataFrame(rows))
        assert not data.duplicated(keys + ["lead"]).any()
        assert data.groupby(keys).lead.nunique().eq(20).all()
        data.to_csv(root / f"leads_{view}.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(actions).to_csv(root / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.concat(labelled, ignore_index=True).to_csv(root / "native_strata.csv", index=False)
    pd.concat(enrolment, ignore_index=True).to_csv(root / "intervention_energy.csv", index=False)
    save_receipt(root, "receipt.json", fits=receipts, definition=sha_file(root / "definition.json"),
                 updates=len(receipts) * limit, new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="measured", choices=("measured", "mixed"))
    parser.add_argument("--seed", default=42, type=int, choices=(42, 7, 109))
    parser.add_argument("--steps", default=960, type=int, choices=STEPS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.role, args.seed, args.smoke, args.steps)
