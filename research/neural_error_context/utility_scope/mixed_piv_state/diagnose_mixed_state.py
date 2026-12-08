"""Test forward state dependence and training credit on the expanded PIV fold."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_blend import draws
from fit_dynamic import setup
from fit_mixed_piv import HERE, OUT as MIXED, STEPS, base_meta, dosage, subset, union, weights
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import BASE, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import SPLITS, loaded_bridge
from score_blend import file_view

OUT = HERE / "state_mechanism"


def run():
    tag, seed, name = 3, 42, "measured_expanded"
    previous = MIXED / str(seed) / str(tag)
    trusted(previous, "substitutions.csv.gz")
    nr, raw, stamp = data("source")
    p, y, w, _, allowed, _, parents = prepare(nr, raw, stamp, tag)
    mr, mp, my, _, bridge = loaded_bridge(tag)
    groups = SPLITS[tag]
    mid = np.flatnonzero(mr.panel.eq("source_new") & ~mr.group.isin(groups))
    original = np.concatenate([draws(nr, allowed, s) for s in (seed, seed+159, seed+160)])
    schedule, donor = dosage(nr, mr, mid, original, seed)
    read = pd.read_csv(previous / "substitutions.csv.gz")
    assert np.array_equal(read[["numeric_i", "numeric_j"]].to_numpy(), original[:, :2])
    assert np.array_equal(read[["measured_i", "measured_j"]].to_numpy(), donor)
    mw, _ = weights(mr, mp, my, mid)
    f, target, scale = union(p, mp), torch.cat((y, my)), torch.cat((w, mw))
    OUT.mkdir(exist_ok=True)
    spec = OUT / "definition.json"
    write(spec, dict(code=digest(Path(__file__)), previous=digest(previous / "receipt.json"), numerical=parents,
                     measured=bridge, fold=tag, seed=seed, checkpoint=STEPS[-1],
                     scope=name, exploratory_chosen_after_pilot=True, held_groups=list(groups)))
    for intervention in ("reset", "detach"):
        fit(f, target, scale, schedule["full"], OUT / intervention, "one_native", seed,
            digest(spec), mode=intervention, checkpoints=(STEPS[-1],))
        print(intervention, "fitted", flush=True)

    j = np.flatnonzero(mr.panel.eq(name) & mr.group.isin(groups))
    test, truth, rows = subset(mp, j), my[j].cpu(), base_meta(mr.iloc[j])
    step = STEPS[-1]
    natural = previous / "full" / "one_native" / f"step{step}.pt"
    parallel = previous / "full" / "parallel_native" / f"step{step}.pt"
    choices = (("single", "one_native", natural, "natural"),
               ("parallel", "parallel_native", parallel, "natural"),
               ("same_weights_reset", "one_native", natural, "reset"),
               ("retrained_reset", "one_native", OUT/"reset"/f"step{step}.pt", "reset"),
               ("retrained_detach", "one_native", OUT/"detach"/f"step{step}.pt", "natural"))
    out = []
    base = test.centre.cpu()
    output_rows(out, rows, BASE, step, seed, base, truth, base)
    for label, arm, path, mode in choices:
        value, _, _ = predict(test, arm, path, intervention=mode)
        output_rows(out, rows, label, step, seed, value.cpu(), truth, base)
    table = pd.DataFrame(out)
    table.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    scored = file_view(table)
    scored.to_csv(OUT / "files.csv.gz", index=False, compression=GZIP)
    cols = ["mse", "first", "late5", "mean_field", "dynamic", "lag1", "lag4", "fluctuation", "fluct_corr"]
    averaged = scored.groupby(["arm", "rate"])[cols].mean()
    averaged.to_csv(OUT / "absolute.csv")
    save(OUT, definition=digest(spec), trained_updates=2*len(original), primary_originals=int(rows.file.nunique()),
         original_seed=seed, selection_is_exploratory=True,
         new_native_denoises=0, new_confirmation_opened=0)
    print(averaged.xs("pooled", level="rate").to_string(), flush=True)


if __name__ == "__main__":
    setup()
    run()
