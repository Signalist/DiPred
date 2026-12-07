"""Fit group-held-out, matched neural roughness readouts of fixed 20-frame forecasts."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_coverage import records
from issue_centres import observed
from ridge_data import FOLDS, SCALE, fold_arrays
from roughness_model import ARMS, Readout, features, mapped
from run_innovations import read_json
from score_external import GZIP
from spectral_phase_data import load
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fit"
STEPS = (320, 640)
REFS = ("native", "strong_direct", "simple_refit", "strong_state_history",
        "ordinary_logit", "ordinary_ridge", "empirical", "fforma6")


@torch.no_grad()
def banks():
    panels, receipts = load()
    trace = read_json(ROOT.parent / "observed_roughness/diagnostic/receipt.json")
    assert receipts == trace["inputs"]
    numerical, numerical_issue = observed("numerical")
    base_archive = ROOT.parent / "cross_cadence_state/score/receipt.json"
    assert read_json(base_archive)["targets"] == receipts
    all_ = {}
    for unit, p in panels.items():
        table = pd.DataFrame(p.rows)
        rate = torch.as_tensor(table.rate.to_numpy(), device=p.x.device)
        if unit == "measured":
            center = p.base
        else:
            match = lambda row: tuple(row[k] for k in ("file", "boundary", "rate", "origin"))
            assert [match(r) for r in p.rows] == [match(r) for r in numerical["rows"]]
            assert torch.equal(p.x.cpu(), numerical["x"])
            center = numerical["pred"]["42"]["full"].cuda()
        inputs = {}
        for arm in ARMS:
            if arm == "aligned":
                shared = features(p.x, center, p.pure, p.native, rate)
            head_base = p.pure if arm == "strict_history" else center
            f = features(p.x, head_base, p.pure, p.carrier, rate) if arm in ("history_query", "strict_history") else shared
            inputs[arm] = (head_base, mapped(f, arm))
        last = p.x[:, :, -1:].expand_as(p.x)
        refs = {q: p.refs[q] for q in REFS if q in p.refs}
        refs.update(anchor=center, zero_anchor=p.pure, persistence=last, past_mean=p.x.mean(2, keepdim=True).expand_as(p.x))
        assert all(torch.isfinite(v).all() for anchor, f in inputs.values() for v in (anchor, *f))
        all_[unit] = dict(table=table, rows=p.rows, x=p.x, y=p.target, inputs=inputs, refs=refs)
    proofs = dict(diagnostic=sha_file(ROOT.parent / "observed_roughness/diagnostic/receipt.json"),
                  inputs=receipts, older_score=sha_file(base_archive), numerical_issue=sha_file(numerical_issue))
    return all_, proofs


def batches(table, indices, seed, fold):
    lookup = {}
    for name, file in table.iloc[indices].groupby("file"):
        lookup[name] = [piece.sort_values("rate").index.tolist() for _, piece in file.groupby("boundary")]
        assert all(tuple(table.loc[pair, "rate"]) == (1, 2) for pair in lookup[name])
    rng = np.random.default_rng(seed + 101 * fold)
    return [[j for f in rng.choice(sorted(lookup), 4, replace=False)
             for j in lookup[f][rng.integers(len(lookup[f]))]] for _ in range(STEPS[-1])]


def fit(panel, arm, order, folder, seed, stamp):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "receipt.json"
    if receipt.exists():
        note = read_json(receipt)
        assert note["definition"] == stamp and read_json(folder / "order.json") == order
        assert all(sha_file(folder / k) == v for k, v in note["products"].items())
        return
    torch.manual_seed(seed)
    readout = Readout().cuda()
    optimizer = torch.optim.AdamW(readout.parameters(), lr=.0008, weight_decay=.0001)
    base, cues = panel["inputs"][arm]
    logs = []
    for step, indices in enumerate(order, 1):
        inc, hidden = readout(*(f[indices] for f in cues))
        if step == 1:
            assert inc.count_nonzero().item() == 0
        loss = ((base[indices] + inc - panel["y"][indices]) / SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad = torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.)
        cond_grad = readout.condition.weight.grad.norm()
        query_grad = readout.embed.weight.grad.norm()
        if step == 2:
            assert cond_grad.item() > 0 and query_grad.item() > 0
            assert readout.observe.weight.grad.norm().item() > 0
        optimizer.step()
        v = (loss.mean(), loss[:, :, :1].mean(), loss[:, :, :5].mean(), loss[:, :, -5:].mean(),
             inc.square().mean(), hidden.var(), grad, cond_grad, query_grad)
        logs.append([step, *torch.stack(v).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(readout.state_dict(), folder / f"step{step}.pt")
    assert np.isfinite(logs).all()
    pd.DataFrame(logs, columns=["step", "scaled_mse", "first", "early5", "late5", "increment_energy",
        "state_variance", "gradient", "conditioning_gradient", "query_gradient"]).to_csv(folder / "train.csv", index=False)
    write(folder / "order.json", order)
    write(receipt, dict(definition=stamp, updates=len(order), parameters=sum(p.numel() for p in readout.parameters()),
          products={f.name: sha_file(f) for f in folder.iterdir() if f != receipt}))


def restore(folder, step):
    path = folder / f"step{step}.pt"
    receipt = read_json(folder / "receipt.json")
    assert sha_file(path) == receipt["products"][path.name]
    model = Readout().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return model


def target_meta(panel, ids, unit):
    meta = [dict(panel["rows"][i], domain=f"{unit}_controlled_cylinder", member=0) for i in ids]
    truth = panel["y"][ids].cpu()
    return SimpleNamespace(rows=meta, target=truth, mask=torch.ones_like(truth[:, 0], dtype=torch.bool))


def metrics(meta, predict, arm, step, seed, fold, unit):
    return [dict(v, modality=unit, fold=fold)
            for v in records(meta, predict.cpu(), "roughness_readout", arm, step, seed)]


@torch.inference_mode()
def measure(panel, ids, arm, step, seed, fold, unit, model):
    base, cues = panel["inputs"][arm]
    meta = target_meta(panel, ids, unit)
    truth = meta.target.cuda()
    increment = model(*(f[ids] for f in cues))[0]
    issued = base[ids]
    residual = truth - issued
    columns = torch.stack([residual.square().mean((1, 3, 4)),
                           (2 * residual * increment).mean((1, 3, 4)), increment.square().mean((1, 3, 4))], dim=-1)
    forecast = issued + increment
    delta = (truth - forecast).square().mean((1, 3, 4))
    torch.testing.assert_close(delta, columns[..., 0] - columns[..., 1] + columns[..., 2], rtol=5e-5, atol=1e-8)
    raw = []
    for row, lead_values in zip(meta.rows, columns.cpu().tolist()):
        for lead, (risk, alignment, energy) in enumerate(lead_values, 1):
            raw.append(dict(modality=unit, fold=fold, file=row["file"], group=row["group"], rate=row["rate"],
                            boundary=row["boundary"], lead=lead, arm=arm, checkpoint=step, seed=seed,
                            baseline=risk, twice_dot=alignment, energy=energy))
    return metrics(meta, forecast, arm, step, seed, fold, unit), raw


def check_initial(data, seed):
    measured = data["measured"]
    table = measured["table"]
    used, held = fold_arrays(measured["rows"], FOLDS[0])
    i = batches(table, used, seed, 0)[0]
    base, a = measured["inputs"]["aligned"]
    _, b = measured["inputs"]["shifted"]
    torch.testing.assert_close(a[2][:, 2:4].square().mean((2, 3)), b[2][:, 2:4].square().mean((2, 3)))
    assert torch.equal(a[2][:, :2], b[2][:, :2]) and not torch.equal(a[2][:, 2:4], b[2][:, 2:4])
    for arm, (head_base, cues) in measured["inputs"].items():
        readout = Readout().cuda()
        initial = readout(*(f[i] for f in cues))[0]
        assert torch.equal(head_base[i] + initial, head_base[i])
        (initial + head_base[i] - measured["y"][i]).square().mean().backward()
        assert readout.issue.weight.grad.norm() > 0
        assert not (set(i) & set(held))
        print("real fit windows:", len(i), "arm:", arm, "parameters:", sum(p.numel() for p in readout.parameters()), flush=True)


def main(seed, arms, smoke):
    configure()
    torch.set_num_threads(4)
    data, proofs = banks()
    check_initial(data, seed)
    if smoke:
        return
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    binding = out / "definition.json"
    definition = dict(code=sha_file(__file__), model=sha_file(ROOT / "roughness_model.py"),
        protocol=sha_file(ROOT / "PROTOCOL.md"), data=proofs, seed=seed, arms=list(arms), folds=[list(g) for g in FOLDS],
        steps=list(STEPS))
    if binding.exists():
        assert read_json(binding) == definition
    else:
        write(binding, definition)
    anchor = sha_file(binding)
    physical_rows, signed_rows, anchors, split_rows = [], [], {}, []
    for fold, excluded in enumerate(FOLDS):
        train, _ = fold_arrays(data["measured"]["rows"], excluded)
        order = batches(data["measured"]["table"], train, seed, fold)
        held_by_domain = []
        for unit, panel in data.items():
            _, ids = fold_arrays(panel["rows"], excluded)
            held_by_domain.append((unit, panel, ids))
            split_rows.append(dict(modality=unit, fold=fold, windows=len(ids),
                                   files=len({panel["rows"][i]["file"] for i in ids}),
                                   fit_windows=len(train), fit_files=len({data["measured"]["rows"][i]["file"] for i in train})))
            if unit == "measured":
                assert all(set(b).isdisjoint(ids) for b in order)
            for arm, field in panel["refs"].items():
                physical_rows.extend(metrics(target_meta(panel, ids, unit), field[ids], arm, 0, seed, fold, unit))
        for arm in arms:
            name = f"{fold}/{arm}"
            folder = out / name
            fit(data["measured"], arm, order, folder, seed, anchor)
            anchors[name] = sha_file(folder / "receipt.json")
            for step in STEPS:
                model = restore(folder, step)
                for unit, panel, indices in held_by_domain:
                    p, s = measure(panel, indices, arm, step, seed, fold, unit, model)
                    physical_rows.extend(p)
                    signed_rows.extend(s)
            print("seed", seed, "fold", fold, "arm", arm, "fit and evaluated", flush=True)
    q = pd.DataFrame(physical_rows)
    keys = ["modality", "file", "boundary", "rate", "checkpoint", "arm"]
    assert not q.duplicated(keys + ["lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q = q.assign(first=q.mse.where(q.lead.eq(1)), early5=q.mse.where(q.lead.le(5)), late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    signed = pd.DataFrame(signed_rows)
    assert not signed.duplicated(keys + ["lead"]).any() and signed.groupby(keys).lead.nunique().eq(20).all()
    signed.to_csv(out / "signed_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(split_rows).to_csv(out / "splits.csv", index=False)
    products = {name: sha_file(out / name) for name in ("physical_leads.csv.gz", "signed_leads.csv.gz", "splits.csv")}
    write(out / "receipt.json", dict(definition=anchor, fits=anchors, updates=len(anchors) * STEPS[-1],
                                   new_native_denoises=0, new_confirmation_opened=0, products=products))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.seed, args.arms, args.smoke)
