"""Repeat the same parallel architecture with matched support and strict history arms."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_signed_state import (FOLDS, OUT as PILOT, ROOT, STEPS, anchors, encode, full_prediction, inputs, load_head,
                              readouts, schedule, train)
from ridge_data import fold_arrays
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure
from utility_data import banks

OUT = ROOT / "parallel_check"
SEEDS = (42, 7, 109)
CONFIGS = {"parallel_signed": "parallel", "parallel_magnitude": "magnitude",
           "parallel_misaligned": "misaligned", "parallel_history_query": "history_query",
           "parallel_zero_native": "zero_native"}


def view(panel, key):
    return {**panel, "encoded": {"parallel": panel["encoded"][key]}}


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data, source, helper = banks()
    fixed = anchors(data)
    encode(data, helper)
    definition = OUT / "definition.json"
    pilot = PILOT / "42" / "receipt.json"
    spec = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PARALLEL.md"), seeds=list(SEEDS),
                inputs=source, score_expanded_anchor=fixed, pilot=sha_file(pilot), arms=CONFIGS, steps=list(STEPS))
    if definition.exists():
        assert read_json(definition) == spec
    else:
        write(definition, spec)
    stamp = sha_file(definition)
    a = data["old"]
    tasks = [("old", fold, *fold_arrays(a["rows"].to_dict("records"), group)) for fold, group in enumerate(FOLDS)]
    tasks.append(("expanded", 3, list(range(len(a["x"]))), list(range(len(data["expanded"]["x"])))))
    results, fits = [], {}
    for seed in SEEDS:
        for tag, fold, f, h in tasks:
            p = data[tag]
            batch = inputs(p, h)
            order = schedule(a, f, seed + fold)
            if seed == 42:
                for name, vel in p["refs"].items():
                    results.extend(readouts(batch, vel[h], name, 0, seed, tag, fold))
            for arm, k in CONFIGS.items():
                location = f"{seed}/{fold}/{arm}"
                folder = OUT / location
                if arm == "parallel_signed" and seed == 42:
                    id_ = f"{fold}/parallel"
                    folder = PILOT / "42" / id_
                    assert sha_file(folder / "receipt.json") == read_json(pilot)["fits"][id_]
                    assert read_json(folder / "order.json") == order
                else:
                    train(view(a, k), order, "parallel", folder, stamp, seed)
                    fits[location] = sha_file(folder / "receipt.json")
                for step in STEPS:
                    model = load_head(folder, step)
                    forecast, _ = full_prediction(view(p, k), h, "parallel", model)
                    results.extend(readouts(batch, forecast, arm, step, seed, tag, fold))
                print(seed, tag, fold, arm, "fit and evaluated", flush=True)
    frame = pd.DataFrame(results)
    key = ["panel", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not frame.duplicated(key+["lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
    frame = frame.assign(first=frame.mse.where(frame.lead.eq(1)), early5=frame.mse.where(frame.lead.le(5)),
                         late5=frame.mse.where(frame.lead.ge(16)))
    physical = OUT / "physical_leads.csv.gz"
    frame.to_csv(physical, index=False, compression=GZIP)
    write(OUT / "receipt.json", dict(definition=stamp, fits=fits, reused_fits=4, steps=len(fits)*STEPS[-1],
          new_native_denoises=0, new_confirmation_opened=0, products={physical.name: sha_file(physical)}))


if __name__ == "__main__":
    main()
