"""Score three refits on identical file-level panels and score seed-42 input contrasts."""

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_phase import pairs

from fit_coverage import BASE, HERE, OUT as FIT, SEED
from repeat_coverage import CONTROL, CONTROLS, OUT as REPLICATED
from score_coverage import METRICS, NATIVE_REFS, ORIG, action_terms, curves, references

OUT = HERE / "replication_score"
SEEDS = (SEED, 7, 109)
GROUPS = ["domain", "panel", "checkpoint", "rate", "arm", "file", "seed"]


def load(folder):
    trusted(folder, "physical_leads.csv.gz")
    raw = pd.read_csv(folder / "physical_leads.csv.gz", low_memory=False)
    lead_key = ["domain", "panel", "arm", "seed", "checkpoint", "input_sha256"]
    assert raw.groupby(lead_key).lead.nunique().eq(20).all()
    assert not raw.duplicated([*lead_key, "lead"]).any()
    return raw


def file_metrics(raw):
    metrics = points(raw)
    by_rate = metrics.groupby(GROUPS)[METRICS].mean().reset_index()
    by_rate["rate"] = by_rate.rate.astype(str)
    pooled = by_rate.assign(rate="pooled").groupby(GROUPS)[METRICS].mean().reset_index()
    return pd.concat((by_rate, pooled), ignore_index=True)


def final_mean(f, expected_seeds):
    key = GROUPS[:-1]
    assert f.groupby(key).seed.nunique().eq(len(expected_seeds)).all()
    return f.groupby(key)[METRICS].mean().reset_index().assign(seed="mean_seed")


def stages(f, new, compare, filename, output=OUT):
    rng = np.random.default_rng(52359)
    bootstraps = {}
    scores = []
    domains = GROUPS[:4]
    for tag, region in f.groupby([*domains, "seed"]):
        by_arm = {arm: v.set_index("file")[METRICS].sort_index() for arm, v in region.groupby("arm")}
        for a in new:
            if a not in by_arm:
                continue
            u = by_arm[a]
            for b in compare:
                if a == b or b not in by_arm:
                    continue
                v = by_arm[b]
                assert u.index.equals(v.index), (a, b, tag)
                if b not in NATIVE_REFS:
                    np.testing.assert_allclose(u["first"], v["first"], atol=1e-10, rtol=3e-6)
                for metric in METRICS[:-1]:
                    result = pairs(u, v, metric, rng)
                    if not result:
                        continue
                    if tag[3] == "pooled" and tag[4] == "mean_seed" and 3 <= len(u) <= 10:
                        n = len(u)
                        if n not in bootstraps:
                            bootstraps[n] = draws(n)
                        lo, hi = interval(u[metric].to_numpy(), v[metric].to_numpy(), *bootstraps[n])
                        result.update(group_lo=lo, group_hi=hi)
                    scores.append(dict(zip([*domains, "seed"], tag), arm=a, reference=b, metric=metric, **result))
    table = pd.DataFrame(scores)
    table.to_csv(output / filename, index=False)
    return table


def average_leads(raw):
    lead_key = ["domain", "panel", "phase", "file", "origin", "input_sha256", "arm", "checkpoint", "rate", "lead"]
    stats = ["mse", "energy", "dot"]
    v = raw.groupby(lead_key, dropna=False)[stats].mean().reset_index()
    assert raw.groupby(lead_key).seed.nunique().eq(len(SEEDS)).all()
    return v


def main():
    OUT.mkdir(exist_ok=True)
    replicate_folders = {seed: REPLICATED / str(seed) for seed in SEEDS if seed != SEED}
    run = load(FIT)
    rep = pd.concat((run, *(load(v) for v in replicate_folders.values())), ignore_index=True)
    controls = load(CONTROL)
    assert set(rep.seed) == set(SEEDS) and set(controls.seed) == {SEED}
    measurements = file_metrics(rep)
    measure_mean = final_mean(measurements, SEEDS)
    prior = references()
    published = pd.concat((prior.assign(seed=str(SEED)), prior.assign(seed="mean_seed")), ignore_index=True)
    merged = pd.concat((measurements.assign(seed=lambda v: v.seed.astype(str)), measure_mean, published), ignore_index=True)
    assert not merged.duplicated(GROUPS).any()
    merged.to_csv(OUT / "files.csv.gz", index=False, compression=GZIP)
    domains = GROUPS[:5]
    merged.groupby([*domains, "seed"])[METRICS].mean().reset_index().to_csv(OUT / "absolute.csv", index=False)
    results = stages(merged, ("new_domain",), ("same_domain", ORIG, BASE, *NATIVE_REFS), "paired.csv")

    compare = pd.concat((run[run.arm.isin(("new_domain", BASE))], controls), ignore_index=True)
    contrast = file_metrics(compare).assign(seed="42")
    contrast.to_csv(OUT / "control_files.csv.gz", index=False, compression=GZIP)
    stages(contrast, ("new_domain",), (*CONTROLS, BASE), "control_paired.csv")
    action_terms(compare, OUT)
    average = OUT / "mean_actions"
    average.mkdir(exist_ok=True)
    leads = average_leads(rep)
    action_terms(leads, average)
    save(average, source="Mean of within-window physical measurements over three fitted seeds.")
    curves(leads, OUT)

    files = {str(k): digest(v / "receipt.json") for k, v in replicate_folders.items()}
    save(OUT, code=digest(HERE / "score_replication.py"), fit=digest(FIT / "receipt.json"),
         replicated=files, controls=digest(CONTROL / "receipt.json"), aggregate_actions=digest(average / "receipt.json"),
         seeds=list(SEEDS), new_native_denoises=0, new_confirmation_opened=0)
    print(results.query('seed=="mean_seed" and checkpoint==480 and rate=="pooled" and metric=="mse" and reference not in @NATIVE_REFS')[
          ["domain", "panel", "reference", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
