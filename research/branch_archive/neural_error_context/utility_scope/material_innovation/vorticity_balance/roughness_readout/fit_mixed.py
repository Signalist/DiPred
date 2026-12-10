"""Fit the same heads with equal original-track exposure in two modalities."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_roughness import (ARMS, FOLDS, OUT as PRIOR, ROOT, STEPS, banks, batches, fit, measure, metrics,
                           restore, target_meta)
from ridge_data import fold_arrays
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "mixed"
SEED = 42


def training_bank(data):
    first, second = data["measured"], data["numerical"]
    result = {}
    for arm in ARMS:
        old, a = first["inputs"][arm]
        new, b = second["inputs"][arm]
        result[arm] = torch.cat((old, new)), tuple(torch.cat((o, n)) for o, n in zip(a, b))
    return dict(y=torch.cat((first["y"], second["y"])), inputs=result)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data, source = banks()
    training = training_bank(data)
    definition = OUT / "definition.json"
    spec = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "MIXED.md"), source=source, seed=SEED, arms=list(ARMS),
                single_medium=sha_file(PRIOR / "42" / "receipt.json"), folds=[list(f) for f in FOLDS], steps=list(STEPS))
    if definition.exists():
        assert read_json(definition) == spec
    else:
        write(definition, spec)
    lock = sha_file(definition)
    fits, predictions, signed_rows, split_rows = {}, [], [], []
    domains = tuple((k, data[k]) for k in ("measured", "numerical"))
    offset = len(data["measured"]["rows"])
    for fold, groups in enumerate(FOLDS):
        parts = []
        samples = []
        for j, (unit, panel) in enumerate(domains):
            i, h = fold_arrays(panel["rows"], groups)
            order = batches(panel["table"], i, SEED + j * 743, fold)
            assert all(set(b).isdisjoint(h) for b in order)
            samples.append([[p + offset * j for p in batch[:4]] for batch in order])
            parts.append((unit, panel, h))
            files = {panel["rows"][p]["file"] for p in i}
            split_rows.append(dict(modality=unit, fold=fold, fit_windows=len(i), fit_files=len(files), held_windows=len(h)))
            for arm, field in panel["refs"].items():
                predictions.extend(metrics(target_meta(panel, h, unit), field[h], arm, 0, SEED, fold, unit))
        combined = [u + v for u, v in zip(*samples)]
        assert all(max(b[:4]) < offset <= min(b[4:]) for b in combined)
        for arm in ARMS:
            key = f"{fold}/{arm}"
            folder = OUT / key
            fit(training, arm, combined, folder, SEED, lock)
            fits[key] = sha_file(folder / "receipt.json")
            for step in STEPS:
                model = restore(folder, step)
                for unit, panel, h in parts:
                    physical, signed = measure(panel, h, arm, step, SEED, fold, unit, model)
                    predictions.extend(physical)
                    signed_rows.extend(signed)
            print("mixed", fold, arm, "fit and evaluated", flush=True)
    q = pd.DataFrame(predictions)
    keys = ["modality", "file", "boundary", "rate", "checkpoint", "arm"]
    assert not q.duplicated(keys + ["lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q = q.assign(first=q.mse.where(q.lead.eq(1)), early5=q.mse.where(q.lead.le(5)), late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(signed_rows).to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(split_rows).to_csv(OUT / "splits.csv", index=False)
    write(OUT / "receipt.json", dict(definition=lock, fits=fits, updates=len(fits) * STEPS[-1], new_native_denoises=0,
          new_confirmation_opened=0, products={n: sha_file(OUT / n)
          for n in ("physical_leads.csv.gz", "signed_leads.csv.gz", "splits.csv")}))


if __name__ == "__main__":
    main()
