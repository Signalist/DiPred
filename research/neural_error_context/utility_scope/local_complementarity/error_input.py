"""Matched observed-error replacements with frozen history and ordinary predictors."""

import json
from pathlib import Path

import pandas as pd

from analyze_alignment import paired
from fit_local import load_model, run_arm, sample_scale
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import HERE, load_pool
from readout_data import FIT, VALID
from score_calibrator import METRICS
from score_local import evaluate


ROOT = HERE / "error_input"
ARMS = ("global_lead", "local_dynamic")
REPLACEMENTS = ("motion", "shifted")
FILE = ["role", "domain", "file", "rate", "arm"]


def modified(data, option):
    x = dict(data)
    if option == "motion":
        x["error"] = x["x"][:, :, -5:].diff(dim=2)
    elif option == "shifted":
        x["error"] = x["error"].roll((8, 16), dims=(-2, -1))
    return x


def summarizes(raw):
    results = []
    for arm, group in raw.groupby("arm"):
        files = group.groupby(FILE + ["error_input"])[list(METRICS[:5])].mean()
        for name, mask in (("first", group.lead.eq(1)), ("early5", group.lead.le(5)), ("late5", group.lead.ge(16))):
            files[name] = group[mask].groupby(FILE + ["error_input"]).mse.mean()
        files = files.reset_index()
        for cohort, block in [("all_domains", files), *files.groupby("domain")]:
            for b in (*REPLACEMENTS, "fixed_combo", "fixed_history"):
                for m in METRICS:
                    values = block[block.error_input.isin(("aligned", b))]
                    if outcome := paired(values, m, "error_input", "aligned", b):
                        results.append(dict(arm=arm, cohort=cohort, reference=b, metric=m, **outcome))
    pd.DataFrame(results).to_csv(ROOT / "paired.csv", index=False)
    raw.groupby(FILE + ["error_input"])[["mse", "dynamic", "lag1", "lag4"]].mean().reset_index().to_csv(
        ROOT / "files.csv.gz", index=False)


def main():
    device()
    native_defaults()
    train, rows, provenance = load_pool(FIT)
    scale = float(sample_scale(train["x"]).median())
    valid, meta, data = load_pool(VALID)
    fits = {}
    for option in REPLACEMENTS:
        folder = ROOT / option
        variant = modified(train, option)
        recipe = dict(provenance, intervention=option, intervention_code=digest(Path(__file__)))
        for arm in ARMS:
            run_arm(folder, variant, rows, recipe, arm, 42, 900, scale, True)
        fits[option] = {arm: load_model(folder, 42, arm) for arm in ARMS}
    seen = []
    for option, models in fits.items():
        fresh = evaluate(modified(valid, option), meta, {42: models})
        seen.append(fresh[fresh.arm.isin(ARMS)].assign(error_input=option))
    base = pd.read_csv(HERE / "balanced/physical_leads.csv.gz", low_memory=False)
    for option in ("fixed_combo", "fixed_history"):
        control = base[base.arm.eq(option)]
        seen.extend(control.assign(arm=a, error_input=option) for a in ARMS)
    seen.append(base[base.arm.isin(ARMS)].assign(error_input="aligned"))
    raw = pd.concat(seen, ignore_index=True)
    assert len(raw) == 74400
    assert len({r["sampled_draws_sha"] for a in fits.values() for _, r in a.values()}) == 1
    for arm in ARMS:
        matched = json.loads((HERE / "balanced" / "42" / f"{arm}.json").read_text())
        assert all(a[arm][1]["sampled_draws_sha"] == matched["sampled_draws_sha"] for a in fits.values())
    assert not raw.duplicated(FILE[:4] + ["member", "origin", "arm", "lead", "seed", "error_input"]).any()
    raw.to_csv(ROOT / "physical_leads.csv.gz", index=False)
    summarizes(raw)
    (ROOT / "receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), source=data, windows=len(meta), rows=len(raw), calls=0,
        original_aligned=digest(HERE / "balanced/scores.json"),
        weights={f"{o}_{arm}": info["weight"] for o, nested in fits.items() for arm, (_, info) in nested.items()},
    ), indent=2) + "\n")
    print("Scored", len(raw), "matched observed-error lead rows.", flush=True)


if __name__ == "__main__":
    main()
