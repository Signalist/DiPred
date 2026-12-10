"""Fit conditional second moments using grouped out-of-fold source predictions."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT
from expert_risk import (ARMS, AUX, RiskOperator, context, field_map, issue_from_weights, objectives,
                         observation_terms, predict, risks)
from fit_blend_increment import source_history
from fit_episode import FITS, strategy
from fit_forecast_stress import direct, source_point
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PAIR, load
from fit_response_reliability import assemble
from fit_two_forecasts import ROOT as DUAL, data_profile, history_profile, source_weight
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
STEPS = (240, 480, 960)
ORDER = FITS / "measured_prefix_42_480"
DUAL_RUN = DUAL / "42_960"
NATIVE_FITS = PAIR / "fits" / "measured_42"
HISTORY_FITS = PAIR / "strict_zero_native"


def forecasts(case, ids, archive, base, proxy, models, fold=None, proof=None):
    h = history_profile(case, ids, proxy)
    z = assemble(case, ids, archive, base, proxy)
    a, b = models
    if fold is None:
        issued, historic = direct(a, z), direct(b, h)
    else:
        meta = case.data["rows"].iloc[ids]
        issued = source_point(z, meta, fold, a, "measured")
        historic = source_history(h, meta, fold, DUAL_RUN, proof)
    return data_profile(case, ids, z, issued, historic)


def by_rate(meta, weights):
    return torch.stack([weights[k] for k in meta.rate])[:, None, :, None, None]


def static_moments(profile, motion, direction, meta, y, lead_weights):
    w = by_rate(meta, lead_weights).clamp(0, 1)
    unpacked = context(profile, motion, direction, w, torch.ones_like(w))
    ss, q = observation_terms(y, unpacked)
    a, h, _ = risks(ss, q, unpacked.energy, unpacked.weight)
    fields = torch.cat((ss, a, h), dim=1).mean((3, 4))
    roster = meta.reset_index(drop=True)
    factor = y.new_tensor(1 / roster.file.map(roster.file.value_counts()).to_numpy())
    prior, inverse = {}, {}
    for k in (1, 2):
        mask = roster.rate.to_numpy() == k
        weight = factor[mask, None, None]
        v = (fields[mask] * weight).sum(0) / weight.sum()
        prior[k], r1, r2 = v.unbind(0)
        prior[k] = prior[k].clamp_min(1e-5)
        inverse[k] = r1 / (r1 + r2).clamp_min(1e-7)
    return prior, inverse


def geometry_source(fold, models, archive, base, proxy, panel, match):
    ids = matched_ids(match, len(panel.data["rows"]))["measured"]
    y = panel.data["y"][ids]
    meta = panel.data["rows"].iloc[ids]
    proof = read_json(DUAL_RUN / "receipt.json")["fits"]
    z, m, d = forecasts(panel, ids, archive, base, proxy, models, fold, proof)
    weights = source_weight(meta, z, y, d)
    prior, inverse = static_moments(z, m, d, meta, y, weights)
    w = by_rate(meta, weights).clamp(0, 1)
    pack = context(z, m, d, w, by_rate(meta, prior))
    return pack, y, weights, prior, inverse, ids


def pair_bounds(data, y):
    ss, q = observation_terms(y, data)
    levels = {"oracle_window": (2, 3, 4), "oracle_lead": (3, 4), "oracle_cell": ()}
    return {
        name: ((data.weight * data.energy).sum(dim, keepdim=True) + q.sum(dim, keepdim=True)).div(
            data.energy.sum(dim, keepdim=True).clamp_min(1e-9)
        ).clamp(0, 1) if dim else (data.weight + q / data.energy.clamp_min(1e-9)).clamp(0, 1)
        for name, dim in levels.items()
    }


def fit(path, data, y, order, hold, arm, seed, definition, smoke):
    if not smoke and (path / "receipt.json").is_file():
        old = verify(path)
        assert old["definition"] == definition and old["arm"] == arm
        return
    torch.manual_seed(seed)
    net = RiskOperator().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    trace, validation, grad_check = [], [], []
    start = perf_counter()
    proper, cross = observation_terms(y, data)
    for step, ids in enumerate(order, 1):
        w, delta, moment, state = net(*data.view(ids, arm))
        ss, q, d, base = proper[ids], cross[ids], data.energy[ids], data.weight[ids]
        loss, mse, aux, separate = objectives(w, delta, moment, ss, q, d, base, arm)
        if step in (2, 120, 240, 480, 960) and arm.startswith("joint"):
            weights = (net.query[0].weight, net.hidden[0].weight)
            a, b = [torch.cat([v.flatten() for v in torch.autograd.grad(
                term, weights, retain_graph=True
            )]) for term in (mse.mean(), AUX * aux.mean())]
            grad_check.append([step, *torch.stack((a.norm(), b.norm(), torch.dot(a, b) /
                                                   (a.norm() * b.norm()).clamp_min(1e-20))).tolist()])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        grad = [layer.weight.grad.norm() for layer in (net.query[0], net.support[0], net.hidden[0], net.head)]
        if step == 1:
            assert torch.equal(w, base) and grad[-1] > 0
            issued = data.anchor[ids] + field_map(delta) * data.direction[ids]
            assert torch.equal(issued, data.anchor[ids])
            torch.testing.assert_close(mse.mean() * UNIT ** 2, (issued - y[ids]).square().mean())
        if step == 2:
            assert grad[0] > 0 and grad[2] > 0 and grad[-1] > 0
            if arm != "joint_empty":
                assert grad[1] > 0
        opt.step()
        scaled = mse * UNIT ** 2
        summary = (scaled.mean(), scaled[:, :, 0].mean(), scaled[:, :, :5].mean(), scaled[:, :, -5:].mean(),
                   loss, aux.mean(), separate.mean(), delta.square().mean(), (delta.square() * d).mean() * UNIT ** 2,
                   state.var(), moment.mean(), norm, *grad)
        trace.append([step, perf_counter() - start, *torch.stack(summary).detach().cpu().tolist()])
        if step in STEPS and not smoke:
            path.mkdir(exist_ok=True, parents=True)
            torch.save(net.state_dict(), path / f"step{step}.pt")
            for p, x in hold:
                value = predict(net, x, arm)[0]
                risk = (p.data["y"] - value).square().mean((1, 3, 4))
                lead = pd.DataFrame(risk.cpu().numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step, p.scope, lead.mean(), lead.iloc[0], lead.iloc[:5].mean(), lead.iloc[-5:].mean()])
    frame = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5", "loss", "aux",
                                          "expert_loss", "weight_change", "increment_energy", "state_var",
                                          "moment", "gradient", "query_grad", "support_grad",
                                          "hidden_grad", "head_grad"))
    assert np.isfinite(frame.to_numpy()).all()
    if not smoke:
        frame.to_csv(path / "train.csv", index=False)
        pd.DataFrame(validation, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
            path / "validation.csv", index=False
        )
        pd.DataFrame(grad_check, columns=("step", "predictive_grad", "scaled_aux_grad", "cosine")).to_csv(
            path / "gradient_comparison.csv", index=False
        )
        save_receipt(path, "receipt.json", definition=definition, arm=arm, parameters=sum(
            n.numel() for n in net.parameters()
        ), updates=len(order), sample_indices=sum(map(len, order)), new_native_denoises=0,
                     seconds=perf_counter() - start, new_confirmation_opened=0)


def restore(path, step):
    w = path / f"step{step}.pt"
    assert sha_file(w) == read_json(path / "receipt.json")["products"][w.name]
    net = RiskOperator().cuda().eval()
    net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    return net


def moment_rows(p, x, weights, moment, fold, seed, arm, step):
    actual, q = observation_terms(p.data["y"], x)
    da = weights - x.weight
    values = dict(moment=moment, true_moment=actual, product=da * x.energy, true_product=q,
                  squared_moment_error=(moment - actual).square(),
                  static_moment_error=(x.prior - actual).square(), squared_product_error=(da * x.energy - q).square(),
                  static_product_error=q.square(), weight=weights, initial_weight=x.weight,
                  risk_reduction=2 * da * q - da.square() * x.energy)
    span = torch.stack([v.mean((1, 3, 4)) for v in values.values()], dim=-1).cpu().numpy()
    dimensions = p.data["rows"][["file", "group", "boundary", "rate"]].reset_index(drop=True)
    common = dimensions.loc[dimensions.index.repeat(20)].reset_index(drop=True)
    details = pd.DataFrame(span.reshape(-1, len(values)), columns=list(values))
    return pd.concat((common, details), axis=1).assign(scope=p.scope, fold=fold, arm=arm, seed=seed,
                                                       checkpoint=step, lead=np.tile(np.arange(1, 21), len(x)))


def run(seed, budget, smoke):
    target = ROOT / "fits" / f"{seed}_{budget}"
    bank, archive = MatchedWindows(), HiddenArchive()
    dependencies = (ORDER, DUAL_RUN, NATIVE_FITS, HISTORY_FITS)
    ident = dict(code={k: sha_file(ROOT / k) for k in ("PROTOCOL.md", "expert_risk.py", "fit_joint_risk.py")},
                 source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                 dependencies={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json") for p in dependencies},
                 seed=seed, steps=budget, arms=list(ARMS), selection="fixed 960-step comparison")
    definition = target / "definition.json"
    if not smoke:
        target.mkdir(exist_ok=True, parents=True)
        if not definition.exists():
            write(definition, ident)
        assert read_json(definition) == ident
    rows, oracle_rows, moments, utility, scales, receipts = [], [], [], [], [], {}
    for f in range(len(FOLDS)):
        a, _, targets, matching, _, cutoff, *_ = bank.fold(f)
        base, proxy = strategy("measured", f, 42, cutoff)
        paths = [p / str(f) / "pair_mse" for p in (NATIVE_FITS, HISTORY_FITS)]
        for p, q in zip(paths, (NATIVE_FITS, HISTORY_FITS)):
            assert sha_file(p / "receipt.json") == read_json(q / "receipt.json")["fits"][f"{f}/pair_mse"]
        models = [load(p, 960) for p in paths]
        train, truth, w, s, inv, selected = geometry_source(f, models, archive, base, proxy, a, matching)
        schedule = read_json(ORDER / str(f) / "direct_moment" / "order.json")
        turns = (schedule + schedule)[:budget]
        assert len(turns) == budget
        if smoke:
            for arm in ARMS:
                fit(target, train, truth, turns[:6], [], arm, seed, None, True)
            print("Exact frozen initialization and live conditional gradients for all five controls.", flush=True)
            return
        write(target / f"order_{f}.json", turns)
        for k in (1, 2):
            scales.extend(dict(fold=f, rate=k, lead=t, weight=p, mean_second_moment=v, inverse_weight=iv)
                          for t, (p, v, iv) in enumerate(zip(w[k].tolist(), s[k].tolist(), inv[k].tolist()), 1))
        source_keys = set(tensor_keys(a.data["x"][selected]))
        held = []
        for p in targets:
            assert source_keys.isdisjoint(tensor_keys(p.data["x"]))
            meta = p.data["rows"]
            z, m, d = forecasts(p, slice(None), archive, base, proxy, models)
            x = context(z, m, d, by_rate(meta, w).clamp(0, 1), by_rate(meta, s))
            held.append((p, x))
            def public(name, v):
                records(rows, p, f, name, 0, seed, v.cpu())
            public("native", p.data["refs"]["native"])
            public("native_neural", z.anchor - .5 * d)
            public("history_neural", z.anchor + .5 * d)
            public("average", z.anchor)
            public("source_lead_blend", x.anchor)
            public("source_inverse", issue_from_weights(x, by_rate(meta, inv)))
            for name, result in pair_bounds(x, p.data["y"]).items():
                records(oracle_rows, p, f, name, 0, seed, issue_from_weights(x, result).cpu())
        for arm in ARMS:
            path = target / str(f) / arm
            fit(path, train, truth, turns, held, arm, seed, sha_file(definition), False)
            receipts[f"{f}/{arm}"] = sha_file(path / "receipt.json")
            for step in (k for k in STEPS if k <= budget):
                net = restore(path, step)
                for p, x in held:
                    point, weights, moment = predict(net, x, arm)
                    records(rows, p, f, arm, step, seed, point.cpu())
                    if arm == "joint_signed":
                        a_risk, h_risk, cov = risks(moment, (weights - x.weight) * x.energy, x.energy, x.weight)
                        torch.testing.assert_close(a_risk + h_risk - 2 * cov, x.energy, rtol=1e-4, atol=2e-6)
                        assert (cov.square() - a_risk * h_risk).max() < 2e-5
                        result = issue_from_weights(x, a_risk / (a_risk + h_risk).clamp_min(1e-9))
                        records(rows, p, f, "zero_covariance_at_issue", step, seed, result.cpu())
                    if step == budget:
                        moments.append(moment_rows(p, x, weights, moment, f, seed, arm, step))
                        signed_rows(utility, p, arm, "source_lead_blend", f, seed, step, point.cpu(),
                                    (point - x.anchor).cpu())
            print(f"Fold {f} seed {seed} {arm}: complete {budget} updates.", flush=True)
    dims = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    for name, items in (("physical_leads.csv.gz", rows), ("oracle_leads.csv.gz", oracle_rows)):
        rows = with_columns(pd.DataFrame(items))
        assert not rows.duplicated(dims + ["lead"]).any() and rows.groupby(dims).lead.nunique().eq(20).all()
        rows.to_csv(target / name, index=False, compression=GZIP)
    pd.concat(moments, ignore_index=True).to_csv(target / "moment_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(utility).to_csv(target / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(scales).to_csv(target / "source_coefficients.csv", index=False)
    save_receipt(target, "receipt.json", definition=sha_file(definition), fits=receipts,
                 updates=len(receipts) * budget, new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=(42, 7, 109), default=42, type=int)
    parser.add_argument("--steps", choices=STEPS, default=960, type=int)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(opts.seed, opts.steps, opts.smoke)
