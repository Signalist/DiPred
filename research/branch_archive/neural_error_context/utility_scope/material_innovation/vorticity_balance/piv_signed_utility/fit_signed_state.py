"""Train matched signed observation-context readouts under a frozen one-issue protocol."""
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire import CACHE as DEV_CACHE
from acquire_poitiers import sha_file, write
from fit_coverage import records
from issue_centres import load_centres
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP
from signed_state_model import ARMS, COMMON_SCALE, SignedState, prepare, recurrence
from train_prefix import configure
from utility_data import ROOT, backtest, banks

OUT = ROOT / "state"
STEPS = (160, 480)
SEED = 42
BASE = "measured_mean"
PURE = "measured_zero_mean"


def anchors(data):
    old = load_centres("measured")
    ids = ["file", "boundary", "rate"]
    left = [tuple(r[k] for k in ids) for r in old["rows"]]
    right = list(data["old"]["rows"][ids].itertuples(index=False, name=None))
    assert left == right
    extras = ROOT / "known_anchor/issue.json"
    old_ref, new_ref = data["old"]["refs"], data["expanded"]["refs"]
    old_ref[BASE] = (old["anchor"] + old["mean_native"]).cuda()
    old_ref[PURE] = (old["anchor"] + old["mean_history"]).cuda()
    lock = read_json(extras)
    path = DEV_CACHE / lock["cache"]
    assert sha_file(path) == lock["tensor"] and lock["native_reused_only"]
    data_ = torch.load(path, map_location="cuda", weights_only=True)
    for k in (BASE, PURE):
        new_ref[k] = data_[k]
    return sha_file(extras)


@torch.no_grad()
def encode(data, helper):
    for q in data.values():
        x = q["x"]
        refs = q["refs"]
        h = refs[PURE]
        e = torch.cat([backtest(x[j:j+8], helper) for j in range(0, len(x), 8)])
        rate = torch.as_tensor(q["rows"].rate.to_numpy(), device=x.device)
        used = {}
        for arm in ARMS:
            base = h if arm == "zero_native" else refs[BASE]
            b = refs["strict_full"] if arm in ("history_query", "zero_native") else refs["native"]
            used[arm] = base, prepare(x, base, b, h, e, rate, arm)
        q["encoded"] = used


def loop_parity():
    rng = torch.Generator().manual_seed(899)
    n, c, t, h, w = 2, 3, 20, 2, 4
    z = torch.randn(n, c, h, w, generator=rng, dtype=torch.float64)
    q = torch.randn(n, c, t, h, w, generator=rng, dtype=torch.float64).requires_grad_()
    a = torch.rand(n, c, t, h, w, generator=rng, dtype=torch.float64) * .98 + .01
    z_loop = z
    history = []
    for j in range(t):
        z_loop = z_loop * a[:, :, j] + (1-a[:, :, j]) * q[:, :, j]
        history.append(z_loop)
    explicit = torch.stack(history, dim=2)
    batched = recurrence(z, q, a)
    torch.testing.assert_close(explicit, batched)
    g1, = torch.autograd.grad(explicit.square().sum(), q, retain_graph=True)
    g2, = torch.autograd.grad(batched.square().sum(), q)
    torch.testing.assert_close(g1, g2)
    return float((explicit - batched).abs().max()), float((g1 - g2).abs().max())


def schedule(panel, selected, seed):
    rows = panel["rows"]
    pool = {}
    for key, group in rows.iloc[selected].groupby("file"):
        pool[key] = [part.sort_values("rate").index.tolist() for _, part in group.groupby("boundary")]
        assert all(tuple(rows.loc[j, "rate"]) == (1, 2) for j in pool[key])
    rng = np.random.default_rng(seed)
    return [[i for f in rng.choice(sorted(pool), 4, replace=False) for i in pool[f][rng.integers(len(pool[f]))]]
            for _ in range(STEPS[-1])]


def train(panel, order, arm, folder, lock, seed):
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / "receipt.json"
    if receipt.exists():
        prior = read_json(receipt)
        assert prior["definition"] == lock and read_json(folder / "order.json") == order
        assert all(sha_file(folder / k) == v for k, v in prior["products"].items())
        return
    torch.manual_seed(seed)
    net = SignedState().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0008, weight_decay=.001)
    base, cues = panel["encoded"][arm]
    log = []
    for step, ids in enumerate(order, 1):
        d, state = net(*(v[ids] for v in cues), arm)
        loss = ((base[ids] + d - panel["y"][ids]) / COMMON_SCALE).square()
        if step == 1:
            assert d.count_nonzero().item() == 0
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        branch = net.observe.weight.grad.norm()
        update = net.encode.weight.grad.norm()
        sign = net.error.weight.grad.norm()
        if step == 2:
            assert branch.item() > 0 and update.item() > 0
            assert sign.item() > 0 if arm != "no_support" else sign.item() == 0
        optimizer.step()
        report = (loss.mean(), loss[:, :, :1].mean(), loss[:, :, :5].mean(), loss[:, :, -5:].mean(), d.square().mean(),
                  state.var(), g, branch, update, sign)
        log.append([step, *torch.stack(report).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), folder / f"step{step}.pt")
    cols = ["step","scaled_mse","first","early5","late5","increment_energy","state_variance",
            "gradient","history_gradient","transition_gradient","support_gradient"]
    assert np.isfinite(log).all()
    pd.DataFrame(log, columns=cols).to_csv(folder / "train.csv", index=False)
    write(folder / "order.json", order)
    write(receipt, dict(definition=lock, steps=len(order), parameters=sum(p.numel() for p in net.parameters()),
          products={p.name: sha_file(p) for p in folder.iterdir() if p != receipt}))


def load_head(folder, step):
    path = folder / f"step{step}.pt"
    assert sha_file(path) == read_json(folder / "receipt.json")["products"][path.name]
    model = SignedState().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return model


def inputs(panel, ids):
    tab = panel["rows"].iloc[ids]
    actual = tab.to_dict("records")
    fields = [dict(r, case=str(r["group"]), actual_dt_s=r["dt"], source_equivalent_dt_s=r["dt"]) for r in actual]
    y = panel["y"][ids].cpu()
    return SimpleNamespace(rows=fields, target=y, mask=torch.ones_like(y[:, 0], dtype=torch.bool))


def readouts(batch, result, arm, step, seed, tag, fold):
    return [dict(r, panel=tag, fold=fold) for r in
            records(batch, result.cpu(), "piv_signed_state", arm, step, seed)]


@torch.inference_mode()
def full_prediction(panel, ids, arm, model):
    center, q = panel["encoded"][arm]
    output = []
    diagnostics = []
    for i in range(0, len(ids), 8):
        group = ids[i:i+8]
        d, _ = model(*(a[group] for a in q), arm)
        before = panel["y"][group] - center[group]
        output.append((center[group] + d).cpu())
        terms = torch.stack((before.square().mean((1, 3, 4)), (2*before*d).mean((1, 3, 4)),
                             d.square().mean((1, 3, 4))), dim=2)
        diagnostics.extend(terms.cpu().tolist())
    return torch.cat(output), diagnostics


def main(seed, arms, smoke):
    configure()
    torch.set_num_threads(4)
    match = loop_parity()
    print("recurrence max value and gradient errors", match, flush=True)
    data, proof, helper = banks()
    baseline = anchors(data)
    encode(data, helper)
    if smoke:
        q = data["old"]
        for arm in arms:
            base, cues = q["encoded"][arm]
            net = SignedState().cuda()
            d, state = net(*(v[:2] for v in cues), arm)
            assert not d.count_nonzero() and torch.isfinite(state).all()
            (base[:2] + d - q["y"][:2]).square().mean().backward()
            assert net.output.weight.grad.norm().item() > 0
            print(arm, "passes", sum(p.numel() for p in net.parameters()), flush=True)
        return
    out = OUT / str(seed)
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(code=sha_file(__file__), model=sha_file(ROOT / "signed_state_model.py"),
                loader=sha_file(ROOT / "utility_data.py"), protocol=sha_file(ROOT / "STATE.md"),
                source=proof, known_expanded_anchor=baseline, seed=seed, arms=list(arms),
                checkpoints=list(STEPS), folds=[list(g) for g in FOLDS])
    definition = out / "definition.json"
    if definition.exists():
        assert read_json(definition) == spec
    else:
        write(definition, spec)
    lock = sha_file(definition)
    original = data["old"]
    tasks = [("old", i, *fold_arrays(original["rows"].to_dict("records"), g)) for i, g in enumerate(FOLDS)]
    tasks.append(("expanded", 3, list(range(len(original["x"]))), list(range(len(data["expanded"]["x"])))))
    results, decomposition, folds, fits = [], [], [], {}
    for tag, fold, train_ids, held in tasks:
        panel = data[tag]
        folds.append(dict(panel=tag, fold=fold, train_windows=len(train_ids), held_windows=len(held)))
        batch = inputs(panel, held)
        for k, p in panel["refs"].items():
            results.extend(readouts(batch, p[held], k, 0, seed, tag, fold))
        order = schedule(original, train_ids, seed+fold)
        for arm in arms:
            name = f"{fold}/{arm}"
            folder = out / name
            train(original, order, arm, folder, lock, seed)
            fits[name] = sha_file(folder / "receipt.json")
            for step in STEPS:
                model = load_head(folder, step)
                pred, raw = full_prediction(panel, held, arm, model)
                results.extend(readouts(batch, pred, arm, step, seed, tag, fold))
                for row, values in zip(batch.rows, raw):
                    for lead, (err, dot, energy) in enumerate(values, 1):
                        decomposition.append(dict(panel=tag, seed=seed, fold=fold, file=row["file"], group=row["group"],
                            boundary=row["boundary"], rate=row["rate"], lead=lead, checkpoint=step, arm=arm,
                            anchor_mse=err, twice_dot=dot, energy=energy))
            print(tag, fold, arm, "fit and evaluated", flush=True)
    raw = pd.DataFrame(results)
    keys = ["panel", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not raw.duplicated(keys + ["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(decomposition).to_csv(out / "signed_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(folds).to_csv(out / "splits.csv", index=False)
    write(out / "receipt.json", dict(definition=lock, fits=fits, steps=len(fits)*STEPS[-1], recurrence_verification=list(match),
          new_native_denoises=0, new_confirmation_opened=0, products={
              n: sha_file(out / n) for n in ("physical_leads.csv.gz", "signed_leads.csv.gz", "splits.csv")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.seed, args.arms, args.smoke)
