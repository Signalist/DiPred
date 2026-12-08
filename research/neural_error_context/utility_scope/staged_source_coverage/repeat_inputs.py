"""Repeat the two fixed input interventions at secondary seeds on the same wide schedule."""

from pathlib import Path

import numpy as np
import pandas as pd

from assembled_packets import load_common
from audit_coverage import write
from causal_transport import fit
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

from fit_coverage import BASE, DIRECT, HERE, OUT as INITIAL, SEED, evaluate
from repeat_coverage import CONTROL, CONTROLS, OUT as FITTED, motion, reflected
from score_coverage import action_terms
from score_replication import SEEDS, file_metrics, final_mean, load, stages

OUT = HERE / "replicated_inputs"


def saved_schedule(folder, combined):
    name = "new_domain_schedule.csv.gz"
    trusted(folder, name)
    actual = pd.read_csv(folder / name, low_memory=False)
    assert (actual.slot.to_numpy() == np.tile(np.arange(8), 480)).all()
    assert (actual.step.to_numpy() == np.repeat(np.arange(1, 481), 8)).all()
    keys = ["file", "input_sha256", "rate", "origin", "panel"]
    assert not combined.duplicated(keys).any() and not combined[keys].isna().any().any()
    join = actual.merge(combined.reset_index()[[*keys, "index"]], on=keys,
                        validate="many_to_one", how="left", sort=False)
    assert join.step.equals(actual.step) and not join["index"].isna().any()
    return join["index"].to_numpy().reshape(-1, 8), digest(folder / name)


def repeat(seed, stack, source):
    data, y, w, _, held, opened, stamp = stack
    folder = OUT / str(seed)
    folder.mkdir(exist_ok=True)
    draw, sha = saved_schedule(FITTED / str(seed), source)
    definition = folder / "definition.json"
    write(definition, dict(code=digest(Path(__file__)), protocol=digest(HERE / "INPUT_REPLICATION_PROTOCOL.md"),
                           data=stamp, fit_seed=seed, same_wide_schedule=sha, updates=960))
    frames, transitions, models = [], [], {}
    for name, transform in zip(CONTROLS, (motion, reflected)):
        train = transform(data)
        a = [(rows, bank, transform(p)) for rows, bank, p in held]
        b = [(rows, bank, transform(p)) for rows, bank, p in opened]
        fit(folder / name, train, y, w, draw, DIRECT, seed, digest(definition))
        evaluate(name, train, folder / name, a, b, seed, frames, transitions)
        models[name] = digest(folder / name / "receipt.json")
        print(seed, name, "complete", flush=True)
    pd.DataFrame(frames).to_csv(folder / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(transitions, ignore_index=True).to_csv(folder / "edges.csv.gz", index=False, compression=GZIP)
    save(folder, definition=digest(definition), seed=seed, updates=960, fits=models,
         new_native_denoises=0, new_confirmation_opened=0)


def main():
    from build_relative_source import OUT as SOURCE

    setup()
    OUT.mkdir(exist_ok=True)
    trusted(SOURCE, "folds.csv.gz")
    trusted(INITIAL, "selected_source.csv")
    selected = pd.read_csv(INITIAL / "selected_source.csv", low_memory=False)
    original = pd.read_csv(SOURCE / "folds.csv.gz", low_memory=False)
    table = pd.concat((original, selected), ignore_index=True)
    stack = load_common(INITIAL)
    assert len(table) == len(stack[1])
    physical = [load(INITIAL), load(CONTROL)]
    for seed in SEEDS:
        if seed != SEED:
            repeat(seed, stack, table)
            physical.extend((load(FITTED / str(seed)), load(OUT / str(seed))))
    raw = pd.concat(physical, ignore_index=True)
    raw = raw[raw.arm.isin(("new_domain", *CONTROLS, BASE))]
    measures = file_metrics(raw)
    pooled = final_mean(measures, SEEDS)
    files = pd.concat((measures.assign(seed=lambda p:p.seed.astype(str)), pooled), ignore_index=True)
    files.to_csv(OUT / "files.csv.gz", index=False, compression=GZIP)
    selected = stages(files, ("new_domain",), (*CONTROLS, BASE), "paired.csv", output=OUT)
    for seed, rows in raw.groupby("seed"):
        folder = OUT / f"actions_{seed}"
        folder.mkdir(exist_ok=True)
        action_terms(rows, folder)
        save(folder, seed=int(seed))
    save(OUT, code=digest(Path(__file__)), seeds=list(SEEDS), updates=1920,
         fits={str(seed):digest(OUT / str(seed) / "receipt.json") for seed in SEEDS if seed != SEED},
         new_native_denoises=0, new_confirmation_opened=0)
    print(selected.query('domain=="numerical_cylinder" and checkpoint==480 and rate=="pooled" and metric in ["mse","lag1"]')
          [["seed","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
