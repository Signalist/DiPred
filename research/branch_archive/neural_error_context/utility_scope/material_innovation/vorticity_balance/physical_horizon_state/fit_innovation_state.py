"""Fit signed context changes on existing labeled source windows, preserving each first forecast."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from fit_horizon_state import ROOT, add_rows, fixed_forecast, open_cache, save_receipt, verify
from fit_measured_scope import STEPS, with_columns
from fit_signed_state import inputs, readouts
from frame_reference import rate_id
from initial_inputs import KEYS, fields, fold, observed, sources
from innovation_state import MODES, InnovationState, features
from local_context_operator import SCALE
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

OUT = ROOT / "innovations"
SEED = 42


def pack(part, bank, point, first, salt):
    return features(part, observed(part, bank), first, point, rate_id(part, point), salt)


def train(shard, order, data, point, actual, mode, binding, smoke=False):
    if not smoke and (shard / "receipt.json").exists():
        notes = verify(shard)
        assert notes["definition"] == binding and read_json(shard / "order.json") == order
        return
    torch.manual_seed(SEED)
    net = InnovationState().cuda()
    weights = [v for name, v in net.named_parameters() if name != "lead_weights"]
    optimizer = torch.optim.AdamW([dict(params=weights), dict(params=[net.lead_weights], lr=.008)],
                                  lr=.00055, weight_decay=.001)
    logs = []
    start = perf_counter()
    for j, ix in enumerate(order, 1):
        increment, state, travel = net(*(v[ix] for v in data), mode)
        issued = point[ix] + increment
        assert torch.equal(issued[:, :, 0], point[ix, :, 0])
        if j == 1:
            assert not increment.any() and state.var() > 0
        error = ((issued - actual[ix]) / SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        error.mean().backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), .8)
        history, key = net.value[0].weight.grad.norm(), net.key[0].weight.grad.norm()
        if j == 2:
            assert history > 0 and key > 0
        optimizer.step()
        metrics = (error.mean(), error[:, :, 0].mean(), error[:, :, :5].mean(), error[:, :, -5:].mean(),
                   increment.square().mean(), state.var(), travel.square().mean(), grad, history, key,
                   net.lead_weights.grad.norm())
        logs.append([j, *torch.stack(metrics).detach().cpu().tolist()])
        if not smoke and j in STEPS:
            torch.save(net.state_dict(), shard / f"step{j}.pt")
    assert np.isfinite(logs).all()
    if smoke:
        return
    cols = ["step", "mse", "first", "early5", "late5", "energy", "state_variance", "propagation_energy", "gradient",
            "value_gradient", "key_gradient", "lead_gradient"]
    pd.DataFrame(logs, columns=cols).to_csv(shard / "train.csv", index=False)
    write(shard / "order.json", order)
    save_receipt(shard, "receipt.json", definition=binding, mode=mode, updates=len(order),
                 parameters=sum(v.numel() for v in net.parameters()), wall_s=perf_counter() - start)


def restore(shard, step):
    p = shard / f"step{step}.pt"
    assert sha_file(p) == read_json(shard / "receipt.json")["products"][p.name]
    net = InnovationState().cuda().eval()
    net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    return net


@torch.inference_mode()
def predict(model, data, mode, erase=False):
    return torch.cat([model(*batch, mode=mode, erase=erase)[0].cpu()
                      for batch in zip(*(v.split(8) for v in data))])


def run(smoke):
    panels, groups, middle, archive = sources()
    bank = fields((*panels.values(), middle))
    issued = open_cache()
    definition = OUT / "definition.json"
    binding = dict(code=sha_file(__file__), model=sha_file(ROOT / "innovation_state.py"),
                   carrier=sha_file(ROOT / "horizon_state.py"), archive=archive,
                   nested=sha_file(ROOT.parent / "measured_initial_state/nested_seed/receipt.json"),
                   protocol=sha_file(OUT / "PROTOCOL.md"), arms=list(MODES), steps=list(STEPS), seed=SEED)
    if not smoke:
        if not definition.exists():
            write(definition, binding)
        assert read_json(definition) == binding
    rows, trace, receipts = [], [], {}
    for f, held in enumerate(groups):
        a, b, source, panel, legal, ids, scope = fold(panels, held, middle, f)
        folded = issued["folds"][f]
        assert folded["train_rows"] == source["rows"][KEYS].to_dict("records")
        assert folded["outer_rows"] == legal["rows"][KEYS].to_dict("records") and folded["scope"] == scope
        d, v, z, u = (folded[k].cuda() for k in ("primary_train", "primary_outer", "seed_train", "seed_outer"))
        src = pack(source, bank, d, z, 7930 + f)
        train_point = fixed_forecast(d, z)
        order = draws(a, b, f, SEED)
        if smoke:
            for mode in MODES:
                train(None, order[:5], src, train_point, source["y"], mode, None, smoke=True)
                print("real data smoke passed", f, mode, flush=True)
            return

        test = pack(legal, bank, v, u, 5344 + f)
        centre = fixed_forecast(v, u).cpu()
        truth = inputs(panel, ids)
        for mode in MODES:
            key = f"{f}/{mode}"
            shard = OUT / key
            shard.mkdir(exist_ok=True, parents=True)
            train(shard, order, src, train_point, source["y"], mode, sha_file(definition))
            receipts[key] = sha_file(shard / "receipt.json")
            for step in STEPS:
                net = restore(shard, step)
                change = predict(net, test, mode)
                pred = centre + change
                assert torch.equal(pred[:, :, 0], centre[:, :, 0])
                add_rows(rows, truth, [(mode, step, pred)], scope, SEED, f)
                if step != STEPS[-1] or mode != "integrate_signed":
                    continue
                reset = predict(net, test, mode, erase=True)
                add_rows(rows, truth, [("integrate_reset", step, centre + reset)], scope, SEED, f)
                signal = change - reset
                target = truth.target - centre - reset
                metrics = torch.stack((signal.square().mean((1, 3, 4)), (2 * signal * target).mean((1, 3, 4)),
                                       target.square().mean((1, 3, 4))), dim=-1)
                trace.extend(dict(scope=scope, fold=f, **row, lead=j, energy=energy, dot=dot, base_mse=base)
                             for row, series in zip(folded["outer_rows"], metrics.tolist())
                             for j, (energy, dot, base) in enumerate(series, 1))
            print(f, mode, "matched innovation state evaluated", flush=True)
    raw = with_columns(pd.DataFrame(rows))
    assert raw.groupby(["scope", "file", "boundary", "rate", "arm", "checkpoint"]).lead.nunique().eq(20).all()
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(trace).to_csv(OUT / "state_components.csv", index=False)
    save_receipt(OUT, "receipt.json", definition=sha_file(definition), fits=receipts,
                 updates=len(receipts) * STEPS[-1], new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
