"""Fit strict observed-prefix and source-specific terminal predictors separately."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crosslead_hidden import indexed_fields, normalize
from data_band import MatchedWindows
from fit_hidden import read_fields, train
from fit_horizon_state import save_receipt, verify
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids, ordered_draws
from prefix_model import PrefixVelocity
from ridge_data import FOLDS
from run_innovations import read_json
from terminal_inputs import packets, terminal
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
BANK = ROOT / "predictors"
CUTS = (4, 6, 8)
PREFIX_UPDATES = 480
UNIT = .1


def common_observed(x, rates):
    """Use exactly the ten 0.04 s samples common to both window clocks."""
    assert x.shape[1:] == (2, 20, 32, 64)
    assert rates.shape == (len(x),) and ((rates == 1) | (rates == 2)).all()
    return torch.where((rates == 1).view(-1, 1, 1, 1, 1), x[:, :, 1::2], x[:, :, -10:])


def observed_examples(model, common, cut):
    """Each prediction uses only the data up to its designated cutoff."""
    n = len(common)
    lead = torch.arange(1, 3, device=common.device).repeat(n)
    part = common[:, :, :cut]
    prefix = torch.nn.functional.avg_pool3d(part, (1, 4, 4))
    points, _ = model(prefix.repeat_interleave(2, dim=0), lead.new_full(lead.shape, 2), lead)
    prediction = points.unflatten(0, (n, 2)).transpose(1, 2)
    last = prefix[:, :, -1:].expand_as(prediction)
    truth = torch.nn.functional.avg_pool3d(common[:, :, cut:cut+2], (1, 4, 4))
    return prediction, truth, last


def read_prefix(folder):
    note = verify(folder)
    weight = folder / "prefix.pt"
    assert note["products"][weight.name] == sha_file(weight)
    model = PrefixVelocity().cuda().eval()
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    return model


def fit_prefix(folder, observed, orders, seed, definition):
    if (folder / "receipt.json").exists():
        assert verify(folder)["definition"] == definition
        return read_prefix(folder)
    torch.manual_seed(seed)
    model = PrefixVelocity().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005)
    schedule = np.tile(CUTS, len(orders) // len(CUTS))
    rng = np.random.default_rng(seed)
    rng.shuffle(schedule)
    log = []
    for step, (ids, cut) in enumerate(zip(orders, schedule), 1):
        point, truth, last = observed_examples(model, observed[ids], cut)
        risk = (point - truth).square()
        optimizer.zero_grad(set_to_none=True)
        (risk.mean() / UNIT**2).backward()
        bound = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        stem = model.encoder[0].weight.grad.norm()
        if step == 1:
            assert torch.equal(point, last) and model.readout.grad.norm() > 0
        if step == 2:
            assert stem > 0
        optimizer.step()
        log.append((step, int(cut), risk.mean().item(), (truth - last).square().mean().item(),
                    bound.item(), stem.item()))
    assert np.isfinite(log).all()
    pd.DataFrame(log, columns=("step", "cut", "mse", "persistence_mse", "gradient", "encoder_gradient")
                 ).to_csv(folder / "train.csv", index=False)
    write(folder / "order.json", dict(batches=orders, cuts=schedule.tolist()))
    torch.save(model.state_dict(), folder / "prefix.pt")
    save_receipt(folder, "receipt.json", definition=definition, updates=len(orders),
                 parameters=sum(p.numel() for p in model.parameters()), forecast_target="observed suffix only",
                 new_native_denoises=0, new_confirmation_opened=0)
    return model.eval()


def terminal_inputs(panel, archive, scales, ids=None):
    q, z = packets(read_fields(panel, archive, ids), scales)
    return q, terminal(z)


def fit(seed, folds, smoke):
    torch.backends.cuda.matmul.allow_tf32 = False
    data, hidden = MatchedWindows(), HiddenArchive()
    base = BANK / str(seed)
    if not smoke:
        base.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for f in folds:
        measured, numerical, held, matches, *_ = data.fold(f)
        m = len(measured.data["rows"])
        selected = matched_ids(matches, m)
        m_ids = selected["measured"]
        n_ids = [i-m for i in selected["numerical"]]
        roster = [p.data["rows"].iloc[ids].reset_index(drop=True)
                  for p, ids in ((measured, m_ids), (numerical, n_ids))]
        obs = [p.data["x"][ids] for p, ids in ((measured, m_ids), (numerical, n_ids))]
        sample_hash = [tensor_keys(x) for x in obs]
        assert set(sample_hash[0]).isdisjoint(sample_hash[1])
        for p in held:
            assert set(tensor_keys(p.data["x"])).isdisjoint(sample_hash[0] + sample_hash[1])
        x = torch.cat([
            common_observed(x, x.new_tensor(r.rate.to_numpy())) for x, r in zip(obs, roster)
        ])
        order = ordered_draws(matches, m, 960, seed+f)
        # In each batch, the two issued clocks share identical support fields.
        local = {i:j for j,i in enumerate(selected["mixed"])}
        shared = [[local[i] for i in a] for a in order["mixed"][:PREFIX_UPDATES]]
        paired = sorted({(a[j], a[j+1]) for a in shared for j in range(0, len(a), 2)})
        left, right = zip(*paired)
        assert torch.equal(x[list(left)], x[list(right)])
        obs_order = [[local[i] for i in a[::2]] for a in order["mixed"][:PREFIX_UPDATES]]
        # Each auxiliary update uses four different observed windows.
        assert all(len(set(a))==4 for a in obs_order)
        new_ids = {j+m:i for i,j in enumerate(n_ids)}
        terminal_order = [[new_ids[i] for i in b] for b in order["numerical"]]
        source = read_fields(numerical, hidden, n_ids)
        scales = normalize(indexed_fields(source))
        q, z = packets(source, scales)
        fields = q, terminal(z)
        if smoke:
            model = PrefixVelocity().cuda()
            for c in CUTS:
                a, y, _ = observed_examples(model, x[:4], c)
                alternate = x[:4].clone()
                alternate[:, :, c:] += .235
                b, v, _ = observed_examples(model, alternate, c)
                assert torch.equal(a, b) and not torch.equal(y, v)
            train(base, "hidden_aligned", fields, numerical.base()[n_ids], numerical.data["y"][n_ids],
                  terminal_order[:5], seed, None, [], True)
            print("real-data portfolio smoke", f, len(m_ids), len(n_ids), flush=True)
            continue
        folder = base / str(f)
        folder.mkdir(exist_ok=True)
        settings = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"PROTOCOL.md"),
                        native_archive=sha_file(RECORD/"receipt.json"), source=data.provenance,
                        seed=seed, fold=f, common_dt=.04, cutoffs=list(CUTS),
                        auxiliary_target="20 observed frames only", numerical_future_fit=True,
                        measured_future_fit=False, observations=sample_hash)
        definition = folder / "definition.json"
        if not definition.exists():
            write(definition, settings)
        assert settings == read_json(definition)
        scales_file = folder / "numerical_scales.pt"
        if not scales_file.exists():
            torch.save(tuple(tuple(t.cpu() for t in a) for a in scales), scales_file)
        aux, net = folder / "observed_prefix", folder / "numerical_terminal"
        for p in (aux, net):
            p.mkdir(exist_ok=True)
        fit_prefix(aux, x, obs_order, seed, sha_file(definition))
        print("prefix fitted", seed, f, flush=True)
        val = [(p, {"hidden_aligned":terminal_inputs(p, hidden, scales)}) for p in held]
        train(net, "hidden_aligned", fields, numerical.base()[n_ids], numerical.data["y"][n_ids],
              terminal_order, seed, sha_file(definition), val, False)
        for i,r in enumerate(roster):
            r.assign(observed_sha256=sample_hash[i]).to_csv(folder/f"source_{i}.csv", index=False)
        save_receipt(folder, "receipt.json", definition=sha_file(definition),
                     observed_prefix=sha_file(aux/"receipt.json"), numerical_terminal=sha_file(net/"receipt.json"),
                     excluded_groups=list(FOLDS[f]), new_native_denoises=0, new_confirmation_opened=0)
        receipts[str(f)] = sha_file(folder/"receipt.json")
        print("numerical terminal fitted", seed, f, flush=True)
    if not smoke:
        save_receipt(base, "receipt.json", folds=receipts, updates=len(folds)*(PREFIX_UPDATES+960),
                     new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42,7,109), default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure()
    fit(args.seed, (0,) if args.smoke else tuple(range(len(FOLDS))), args.smoke)
