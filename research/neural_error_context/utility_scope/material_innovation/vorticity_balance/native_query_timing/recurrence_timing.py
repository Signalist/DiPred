"""Cross the Gram-matched direction control with the matched parallel readout."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import BASE, ID, read
from episode_data import Support
from fit_cylinder_state import SNAPSHOTS, normalization, predict, restore, schedule, train_model, verify_clock
from kinematics_data import digest
from motion_controls import RESULTS as MOTION, transformed
from projected_phase import short_issues
from reflect_timing import OUT as REFLECTION, measurement, reflect
from run_innovations import read_json, write
from run_timing import HERE
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from score_timing import CACHE, FORCING, SEEDS, checked
from train_prefix import configure

OUT = HERE / "recurrence"
MODE = "parallel"
PAR = "motion_parallel"


def load_models(fit, idx):
    _, fixed = normalization(fit, idx)
    other, _ = reflect(transformed(fit, idx, PAR, {}))
    controls = {}
    marker = read_json(MOTION / "receipt.json")["parameters"][PAR]
    for seed in SEEDS:
        folder = OUT / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        order = schedule(idx, seed, SNAPSHOTS[-1])
        shared_draws = HERE / "runs" / str(seed) / "draws.csv"
        np.testing.assert_array_equal(np.stack(order), pd.read_csv(shared_draws).to_numpy())
        path = folder / "training.json"
        details = dict(code=digest(Path(__file__)), protocol=digest(HERE / "RECURRENCE.md"),
                       reflection=digest(REFLECTION / "receipt.json"), draws=digest(shared_draws))
        if path.exists():
            r = read_json(path)
            assert r["details"] == details
        else:
            r = dict(details=details, model=train_model(other, idx, MODE, order, seed, fixed, folder))
            write(path, r)
        new = r["model"]
        assert new["params"] == marker[str(seed)]["params"]
        controls[seed] = new
    return controls, marker


def score_source(controls, original, panels):
    table = []
    for name, bank, idx in panels:
        verify_clock(idx, bank)
        legal = transformed(bank, idx, PAR, {})
        wrong, _ = reflect(legal)
        for seed in SEEDS:
            for step in SNAPSHOTS:
                normal = restore(MODE, step, MOTION / PAR / str(seed), {"heads": {MODE: original[str(seed)]}})
                refit = restore(MODE, step, OUT / str(seed), {"heads": {MODE: controls[seed]}})
                fields = dict(par_aligned=predict(normal, legal, idx, MODE), par_reflected=predict(refit, wrong, idx, MODE))
                table.extend(measurement(idx, fields, bank["y"], bank[BASE], seed, step))
        print(name, "parallel controls scored", flush=True)
    return table


def score_forcing(controls):
    issue = read_json(FORCING / "issue.json")
    label = read_json(FORCING / "target.json")
    assert issue["issued_sha256"] == label["issued_sha256"]
    cache = checked(CACHE / issue["issued_path"], issue["issued_sha256"])
    target = checked(CACHE / label["target_path"], label["target_sha256"])
    idx = pd.DataFrame(cache["rows"])
    pd.testing.assert_frame_equal(idx[list(ID)], pd.DataFrame(target["rows"])[list(ID)])
    verify_clock(idx, dict(x=cache["x"], y=target["y"]))
    x = cache["x"].cuda()
    fields = cache["prediction"]
    support = Support()
    bank = dict(x=x, native=fields["native"].cuda(), **{BASE: fields[BASE].cuda()},
                hindcast=torch.cat([short_issues(v.contiguous(), support) for v in x.split(8)]))
    wrong, _ = reflect(transformed(bank, idx, PAR, {}))
    rows = []
    for seed in SEEDS:
        refit = restore(MODE, 600, OUT / str(seed), {"heads": {MODE: controls[seed]}})
        points = dict(par_aligned=fields[f"motion_parallel__{seed}"], par_reflected=predict(refit, wrong, idx, MODE).cpu())
        rows.extend(measurement(idx.assign(panel="used_forcing"), points, target["y"], fields[BASE], seed, 600))
    return rows


def interaction(v):
    return 100*((v[..., 1]-v[..., 0])-(v[..., 3]-v[..., 2]))/v[..., 2]


def summarize(raw):
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    cells = ("rec_aligned", "rec_reflected", "par_aligned", "par_reflected")
    pairs = {
        "direction_rec": ("rec_aligned", "rec_reflected"),
        "direction_par": ("par_aligned", "par_reflected"),
        "recurrence_aligned": ("rec_aligned", "par_aligned"),
        "recurrence_reflected": ("rec_reflected", "par_reflected"),
    }
    output = []
    for scope, p, metrics in (("whole", raw, METRICS), ("same_10_targets", shared_clock(raw), ("mse",))):
        for (panel, checkpoint), block in p.groupby(["panel", "checkpoint"]):
            for rate in (0, 1, 2):
                v = block if rate == 0 else block.loc[block.rate.eq(rate)]
                for seed, part in ((0, v), *v.groupby("seed")):
                    for metric in metrics:
                        g = part.groupby(["group", "file", "arm"])[metric].mean().unstack()
                        assert not g[list(cells)].isna().any().any()
                        meta = dict(panel=panel, scope=scope, checkpoint=checkpoint, rate=rate, seed=seed, metric=metric)
                        for name, pair in pairs.items():
                            output.append(dict(meta, comparison=name, **boot(g[list(pair)], gain)))
                        score = boot(g[list(cells)], interaction)
                        del score["candidate_mse"], score["reference_mse"]
                        output.append(dict(meta, comparison="direction_recurrence_interaction", **score))
    return pd.DataFrame(output)


def main():
    configure()
    panels = read()
    name, fit, idx = next(panels)
    assert name == "fit" and len(idx) == 224
    controls, original = load_models(fit, idx)
    del fit
    previous = read_json(REFLECTION / "receipt.json")
    p = REFLECTION / "physical_leads.csv.gz"
    assert previous["products"][p.name] == digest(p)
    recurse = pd.read_csv(p)
    recurse["arm"] = "rec_"+recurse.arm
    parallel = pd.DataFrame([*score_source(controls, original, panels), *score_forcing(controls)])
    raw = pd.concat([recurse, parallel], ignore_index=True)
    assert not raw.duplicated([*ID, "arm", "checkpoint", "seed", "lead"]).any()
    assert raw.groupby([*ID, "seed", "checkpoint"]).arm.nunique().eq(4).all()
    parallel.to_csv(OUT / "parallel_physical_leads.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summarize(raw).to_csv(OUT / "paired_factorial.csv", index=False)
    products = ["parallel_physical_leads.csv.gz", "paired_factorial.csv", *(f"{s}/training.json" for s in SEEDS)]
    write(OUT / "receipt.json", dict(code=digest(Path(__file__)), reflect=digest(REFLECTION / "receipt.json"),
          original_parallel=digest(MOTION / "receipt.json"), products={k: digest(OUT/k) for k in products},
          independent_confirmation_opened=0, new_native_denoises=0))


if __name__ == "__main__":
    main()
