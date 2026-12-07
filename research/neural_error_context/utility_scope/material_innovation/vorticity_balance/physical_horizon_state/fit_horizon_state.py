"""Fit matched, nested-source physical lead readouts with complete 20-frame MSE."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file, write
import frame_reference
from fit_measured_scope import STEPS, with_columns
from fit_signed_state import inputs, readouts
from horizon_state import MODES, HorizonState, features
from initial_inputs import KEYS, fields, fold, observed, sources
from issue_nested_seed import OUT as NESTED
from local_context_operator import SCALE
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fits"


def save_receipt(out, name, **metadata):
    products = {f.name: sha_file(f) for f in sorted(out.iterdir()) if f.is_file() and f.name != name}
    write(out / name, dict(products=products, **metadata))


def verify(out):
    receipt = read_json(out / "receipt.json")
    assert all(sha_file(out / name) == value for name, value in receipt["products"].items())
    return receipt


def fixed_forecast(base, first):
    return torch.cat((base[:, :, :1] + first.unsqueeze(2), base[:, :, 1:]), dim=2)


def open_cache():
    previous = read_json(NESTED / "receipt.json")
    path = CACHE / previous["cache"]
    assert sha_file(path) == previous["cache_sha256"] and not previous["future_targets_in_cache"]
    return torch.load(path, map_location="cpu", weights_only=True)


def pack(part, bank, point, first):
    return features(part, observed(part, bank), first, point, frame_reference.rate_id(part, point))


def train(out, data, base, target, order, mode, seed, definition, smoke=False):
    receipt = out / "receipt.json"
    if receipt.exists() and not smoke:
        prior = verify(out)
        assert prior["definition"] == definition and read_json(out / "order.json") == order
        return

    torch.manual_seed(seed)
    net = HorizonState().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065, weight_decay=0.001)
    log = []
    start = perf_counter()
    for step, ids in enumerate(order, 1):
        change, state = net(*(v[ids] for v in data), mode)
        assert not change[:, :, 0].any()
        forecast = base[ids] + change
        err = ((forecast - target[ids]) / SCALE).square()
        if step == 1:
            assert torch.equal(forecast, base[ids]) and state.var() > 0
        opt.zero_grad(set_to_none=True)
        err.mean().backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), 0.8)
        enc = net.encoder[0].weight.grad.norm()
        clock = net.clock[0].weight.grad.norm()
        decoder = net.local_head[-1].weight.grad.norm()
        if step == 1:
            assert decoder > 0
        if step == 2:
            assert enc > 0 and clock > 0
        opt.step()
        metrics = (err.mean(), err[:, :, 0].mean(), err[:, :, :5].mean(), err[:, :, -5:].mean(),
                   change.square().mean(), state.var(), grad, enc, clock, decoder)
        log.append([step, *torch.stack(metrics).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(net.state_dict(), out / f"step{step}.pt")
    assert np.isfinite(log).all()
    if smoke:
        return
    cols = ["step", "mse", "first", "early5", "late5", "energy", "state_variance",
            "gradient", "state_gradient", "clock_gradient", "decoder_gradient"]
    pd.DataFrame(log, columns=cols).to_csv(out / "train.csv", index=False)
    write(out / "order.json", order)
    save_receipt(out, "receipt.json", mode=mode, definition=definition, updates=len(log),
                 parameters=sum(v.numel() for v in net.parameters()), wall_s=perf_counter() - start)


def restore(out, step):
    path = out / f"step{step}.pt"
    assert sha_file(path) == read_json(out / "receipt.json")["products"][path.name]
    net = HorizonState().cuda().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net


@torch.inference_mode()
def predict(net, data, mode, erase=False):
    return torch.cat([net(*group, mode=mode, erase=erase)[0].cpu()
                      for group in zip(*(v.split(8) for v in data))])


def add_rows(rows, actual, named, scope, seed, group):
    for arm, step, point in named:
        rows.extend(dict(r, scope=scope) for r in readouts(actual, point, arm, step, seed, "measured", group))


def run(seed, modes, smoke):
    panels, groups, middle, provenance = sources()
    bank = fields((*panels.values(), middle))
    nested = open_cache()
    out = OUT / str(seed)
    definition = out / "definition.json"
    frozen = dict(code=sha_file(__file__), model=sha_file(ROOT / "horizon_state.py"),
                  protocol=sha_file(ROOT / "PROTOCOL.md"), nested=sha_file(NESTED / "receipt.json"),
                  data=provenance, modes=list(modes), steps=list(STEPS), seed=seed)
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)
        if not definition.exists():
            write(definition, frozen)
        assert read_json(definition) == frozen
    rows, fits, audit, reference_stats = [], {}, [], []
    for f, held in enumerate(groups):
        a, b, fit, panel, legal, ids, scope = fold(panels, held, middle, f)
        issued = nested["folds"][f]
        assert issued["scope"] == scope and issued["train_rows"] == fit["rows"][KEYS].to_dict("records")
        assert issued["outer_rows"] == legal["rows"][KEYS].to_dict("records")
        d, v, z, u = (issued[k].cuda() for k in ("primary_train", "primary_outer", "seed_train", "seed_outer"))
        source = pack(fit, bank, d, z)
        train_point = fixed_forecast(d, z)
        order = draws(a, b, f, seed)
        assert np.allclose(source[-1].cpu().numpy() * 0.02, fit["rows"].dt.to_numpy())
        if smoke:
            for mode in modes:
                train(out, source, train_point, fit["y"], order[:5], mode, seed, None, smoke=True)
                print("real data smoke passed", f, mode, flush=True)
            return
        test = pack(legal, bank, v, u)
        eval_point = fixed_forecast(v, u).cpu()
        actual = inputs(panel, ids)
        add_rows(rows, actual, [("fixed_motion", 0, v), ("seed_only", 0, eval_point)], scope, seed, f)
        result_predictions = {"seed_only": eval_point, "fixed_motion": v.cpu()}

        for mode in modes:
            shard = out / str(f) / mode
            shard.mkdir(exist_ok=True, parents=True)
            train(shard, source, train_point, fit["y"], order, mode, seed, sha_file(definition))
            fits[f"{f}/{mode}"] = sha_file(shard / "receipt.json")
            for step in STEPS:
                net = restore(shard, step)
                delta = predict(net, test, mode)
                point = eval_point + delta
                assert torch.equal(point[:, :, 0], eval_point[:, :, 0])
                add_rows(rows, actual, [(mode, step, point)], scope, seed, f)
                if step == STEPS[-1]:
                    result_predictions[mode] = point
                    if mode == "physical_seed":
                        reset = predict(net, test, mode, erase=True)
                        add_rows(rows, actual, [("physical_seed_reset", step, eval_point + reset)], scope, seed, f)
                        audit.extend(dict(scope=scope, fold=f, **row, lead=j, rms_m_s=value)
                                     for row, by_lead in zip(issued["outer_rows"], (delta - reset).square().mean((1, 3, 4)).sqrt().tolist())
                                     for j, value in enumerate(by_lead, 1))
            print(f"{seed} fold {f} {mode} trained and evaluated", flush=True)

        clocks = legal["rows"].copy().reset_index(drop=True)
        for _, pair in clocks.groupby(["file", "boundary"]):
            i, j = pair.sort_values("rate").index.tolist()
            assert clocks.iloc[i].rate == 1 and clocks.iloc[j].rate == 2
            assert torch.equal(actual.target[i, :, 1::2], actual.target[j, :, :10])
            for mode, value in result_predictions.items():
                fast, slow = value[i, :, 1::2], value[j, :, :10]
                y = actual.target[i, :, 1::2]
                out_fields = torch.stack(((fast - slow).square().mean((0, 2, 3)),
                                          (fast - y).square().mean((0, 2, 3)),
                                          (slow - y).square().mean((0, 2, 3))))
                reference_stats.extend(dict(scope=scope, fold=f, arm=mode,
                                            file=clocks.iloc[i].file, boundary=clocks.iloc[i].boundary,
                                            group=clocks.iloc[i].group, physical_lead_s=(t+1)*0.04,
                                            fast_slow_mse=p, fast_mse=left, slow_mse=right)
                                       for t, (p, left, right) in enumerate(out_fields.T.tolist()))
    raw = with_columns(pd.DataFrame(rows))
    keys = ["scope", "file", "boundary", "rate", "arm", "checkpoint"]
    assert not raw.duplicated(keys + ["lead"]).any()
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(reference_stats).to_csv(out / "common_times.csv", index=False)
    if audit:
        pd.DataFrame(audit).to_csv(out / "erasure.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(definition), fits=fits, new_native_denoises=0,
                 new_confirmation_opened=0, updates=len(fits) * STEPS[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.seed, args.modes, args.smoke)
