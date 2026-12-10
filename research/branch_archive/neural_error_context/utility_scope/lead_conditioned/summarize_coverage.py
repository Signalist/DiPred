"""Compare training coverage at fixed file count and risk-aggregate matched seeds."""

import pandas as pd

from analyze_alignment import paired, render
from fit_probe import targets
from lead_data import HERE
from score_calibrator import METRICS


SEEDS = (42, 7, 109)
REFS = ("excluded_prefix", "frozen_center", "inband_phase", "native", "simple_refit",
        "strong_direct", "empirical", "strong_H", "ordinary_logit")
LABELS = {
    "native": "Native",
    "simple_refit": "SimpleRes",
    "frozen_center": "Frozen strong state",
    "inband_phase": "Centre phase trained in-band",
    "excluded_prefix": "High band excluded",
    "covered_prefix": "High band included, count matched",
}


def run():
    tables = []
    curves = []
    for seed in SEEDS:
        suffix = f"cylinder_high_{seed}"
        include = pd.read_csv(HERE / "coverage_neural" / suffix / "files.csv.gz")
        include = include[include.arm.isin(("prefix", *REFS))].copy()
        include.loc[include.arm.eq("prefix"), "arm"] = "covered_prefix"
        root = "budget1200" if seed == 42 else "coverage_excluded"
        exclude = pd.read_csv(HERE / root / suffix / "files.csv.gz")
        exclude = exclude.loc[exclude.arm.eq("prefix")].assign(arm="excluded_prefix")
        previous_dir = HERE.parent / "physical_clock" / f"phase_all_{seed}"
        phase = pd.read_csv(previous_dir / "files.csv.gz")
        phase = phase.loc[phase.arm.eq("center_full")].assign(arm="inband_phase")
        combined = pd.concat((include, exclude, phase), ignore_index=True)
        assert not combined.duplicated(["role", "domain", "file", "rate", "arm", "seed"]).any()
        tables.append(combined)
        base = pd.read_csv(HERE / "coverage_neural" / suffix / "curves.csv")
        base = base.assign(arm=base.arm.replace({"prefix": "covered_prefix"}))
        mask = pd.read_csv(HERE / root / suffix / "curves.csv")
        mask = mask[mask.arm.eq("prefix")].assign(arm="excluded_prefix")
        older = pd.read_csv(previous_dir / "physical_leads.csv.gz", low_memory=False)
        older = older[targets(older, "cylinder_high") & older.arm.eq("center_full")]
        older = older.groupby(["role", "domain", "rate", "file", "seed", "lead"]).mse.mean()
        older = older.groupby(level=["role", "domain", "rate", "seed", "lead"]).mean().reset_index()
        curves.extend((base, mask, older.assign(arm="inband_phase")))
    file_level = pd.concat(tables, ignore_index=True)
    held = file_level[targets(file_level, "cylinder_high")]
    assert held.file.nunique() == 2
    held.to_csv(HERE / "neural_coverage_files.csv", index=False)
    report = []
    scopes = [("held", held), *((f"rate{r}", a) for r, a in held.groupby("rate"))]
    for scope, cohort in scopes:
        for seed in (*SEEDS, "mean_risk"):
            test = cohort if seed == "mean_risk" else cohort[cohort.seed.eq(seed)]
            for method in ("covered_prefix", "excluded_prefix"):
                for ref in REFS:
                    if method == ref:
                        continue
                    for metric in METRICS:
                        result = paired(test, metric, "arm", method, ref)
                        report.append(dict(cohort=scope, seed=seed, arm=method, reference=ref,
                                           metric=metric, **result))
    pd.DataFrame(report).to_csv(HERE / "neural_coverage_pairs.csv", index=False)
    raw = pd.concat(curves, ignore_index=True)
    raw = raw[raw.arm.isin(LABELS)]
    assert raw.groupby(["rate", "arm", "lead"]).seed.nunique().eq(len(SEEDS)).all()
    values = raw.groupby(["rate", "arm", "lead"]).mse.mean().reset_index()
    dest = HERE / "coverage_figures"
    dest.mkdir(exist_ok=True)
    values.to_csv(dest / "physical_curves.csv", index=False)
    for rate, data in values.groupby("rate"):
        render(data.pivot(index="lead", columns="arm", values="mse"), LABELS, dest / f"held_rate{rate}")


if __name__ == "__main__":
    run()
