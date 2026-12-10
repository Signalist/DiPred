"""Separate a direction from its amplitude with nested file-group calibration."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_roughness import (FOLDS, OUT as FIT, ROOT, STEPS, banks, batches, fit, metrics, restore,
                           target_meta)
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "amplitude"
SEED = 42
ARMS = ("aligned", "shifted", "history_query", "strict_history")


def setup(panels):
    rows = panels["measured"]["table"]
    counts = rows.groupby(rows.group.astype(int)).file.nunique().to_dict()
    plan = []
    for fold, hold in enumerate(FOLDS):
        pool = sorted(set(counts).difference(hold), key=lambda g: (-counts[g], g))
        for cal in pool[:2]:
            train = sorted(set(pool) - {cal})
            plan.append(dict(fold=fold, held=list(hold), calibration=cal, train=train))
    return plan


def rows_in(panel, groups):
    return panel["table"].index[panel["table"].group.astype(int).isin(groups)].tolist()


def weights(physical, direction, indices, rows):
    p = pd.DataFrame([rows[i] for i in indices])
    physical = physical.double()
    direction = direction.double()
    p["dot"] = (physical * direction).mean((1, 2, 3, 4)).cpu().numpy()
    p["energy"] = direction.square().mean((1, 2, 3, 4)).cpu().numpy()
    f = p.groupby(["rate", "file"])[["dot", "energy"]].mean().groupby("rate").mean()
    assert f.index.tolist() == [1, 2]
    return (f["dot"] / f.energy.clip(lower=1e-12)).clip(0, 1).to_dict()


@torch.no_grad()
def calculate(p, indices, model, arm):
    base, views = p["inputs"][arm]
    center = base[indices]
    d = model(*(f[indices] for f in views))[0]
    rates = p["table"].iloc[indices].rate.tolist()
    return center, d, rates


def upper():
    old = FIT / "42"
    p = old / "signed_leads.csv.gz"
    assert sha_file(p) == read_json(old / "receipt.json")["products"][p.name]
    old = pd.read_csv(p)
    rows = []
    for (unit, k, arm), q in old.groupby(["modality", "checkpoint", "arm"]):
        ids = ["file", "rate", "boundary"]
        w = q.groupby(ids)[["baseline", "twice_dot", "energy"]].mean()
        denom = w.energy.clip(lower=1e-12)
        coef = (w.twice_dot / (2 * denom)).clip(lower=0, upper=1)
        win = w.assign(oracle=coef * w.twice_dot - coef.pow(2) * w.energy)
        a = win.groupby(level=["file", "rate"]).mean().groupby(level="rate").mean()
        c = (a.twice_dot / (2 * a.energy.clip(lower=1e-12))).clip(0, 1)
        for r in (1, 2):
            row = a.loc[r]
            rows.append(dict(modality=unit, checkpoint=k, arm=arm, rate=r,
                        window_oracle_pct=100 * row.oracle / row.baseline, scale_oracle=float(c.loc[r]),
                        fixed_rate_oracle_pct=100 * (c.loc[r] * row.twice_dot - c.loc[r] ** 2 * row.energy) / row.baseline,
                        positive_windows=float(w.xs(r, level="rate").twice_dot.gt(0).mean())))
    q = pd.DataFrame(rows)
    a = q.groupby(["modality", "checkpoint", "arm"]).mean(numeric_only=True).reset_index().assign(rate=0)
    return pd.concat((q, a), ignore_index=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    q = upper()
    q.to_csv(OUT / "oracle.csv", index=False)
    data, receipts = banks()
    plan = setup(data)
    coord = OUT / "definition.json"
    spec = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "AMPLITUDE.md"), model=sha_file(ROOT / "roughness_model.py"),
                training=sha_file(ROOT / "fit_roughness.py"), outer=sha_file(FIT / "42" / "receipt.json"),
                data=receipts, pseudo_replicates=2, splits=plan, steps=list(STEPS), arms=list(ARMS))
    if coord.exists():
        assert read_json(coord) == spec
    else:
        write(coord, spec)
    stamp = sha_file(coord)
    m = data["measured"]
    records, scale_rows, fits = [], [], {}
    for entry in plan:
        fold, group = entry["fold"], entry["calibration"]
        i = rows_in(m, entry["train"])
        c = rows_in(m, [group])
        held = rows_in(m, entry["held"])
        assert i and c and held and set(i).isdisjoint(c) and set(i).isdisjoint(held) and set(c).isdisjoint(held)
        order = batches(m["table"], i, SEED + group, fold)
        for arm in ARMS:
            name = f"{fold}/{group}/{arm}"
            folder = OUT / name
            fit(m, arm, order, folder, SEED, stamp)
            fits[name] = sha_file(folder / "receipt.json")
            for step in STEPS:
                model = restore(folder, step)
                center, delta, _ = calculate(m, c, model, arm)
                alpha = weights(m["y"][c] - center, delta, c, m["rows"])
                scale_rows.extend(dict(fold=fold, group=group, arm=arm, checkpoint=step, rate=r, alpha=a,
                                       fit_windows=len(i), calibrate_windows=len(c)) for r, a in alpha.items())
                for unit, p in data.items():
                    ids = rows_in(p, entry["held"])
                    b, update, rates = calculate(p, ids, model, arm)
                    a = update.new_tensor([alpha[r] for r in rates])[:, None, None, None, None]
                    info = target_meta(p, ids, unit)
                    for tag, forecast in (("base", b), ("unchanged", b + update), ("calibrated", b + a * update)):
                        f = metrics(info, forecast, arm, step, SEED, fold, unit)
                        records.extend(dict(v, calibration=group, variant=tag) for v in f)
            print("nested", fold, group, arm, "evaluated", flush=True)
    frame = pd.DataFrame(records)
    keys = ["modality", "file", "boundary", "rate", "checkpoint", "arm", "calibration", "variant"]
    assert not frame.duplicated(keys + ["lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
    frame = frame.assign(first=frame.mse.where(frame.lead.eq(1)), early5=frame.mse.where(frame.lead.le(5)),
                         late5=frame.mse.where(frame.lead.ge(16)))
    frame.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(scale_rows).to_csv(OUT / "scales.csv", index=False)
    write(OUT / "receipt.json", dict(definition=stamp, fits=fits, updates=len(fits) * STEPS[-1], new_native_denoises=0,
          new_confirmation_opened=0, rows=len(frame), products={
              name: sha_file(OUT / name) for name in ("physical_leads.csv.gz", "scales.csv", "oracle.csv")}))


if __name__ == "__main__":
    main()
