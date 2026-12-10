"""Aggregate matched full-fit seeds by the same original files and cadence."""

import pandas as pd

from analyze_alignment import paired, render
from coverage_splits import CYLINDER
from history_basis import HERE
from score_action import LABELS
from score_calibrator import METRICS


CONTRASTS = (("native3", "history3_query"), ("native3", "history3"), ("history3_query", "history3"),
             *(("native3", ref) for ref in ("centre", "native", "simple_refit", "strong_direct",
                                           "strong_H", "ordinary_logit", "ordinary_ridge", "empirical")))
FILE = ["role", "domain", "file", "rate", "arm"]


def main():
    base = HERE / "learned_action"
    other = HERE / "learned_action_repeat"
    files = pd.concat([pd.read_csv(p / "files.csv.gz") for p in (base, other)])
    files = files[files.scope.eq("all")]
    assert set(files.seed) == {7, 42, 109}
    out = []
    for seed in [7, 42, 109, "pooled"]:
        block = files if seed == "pooled" else files[files.seed.eq(seed)]
        cyl = block[block.domain.eq(CYLINDER)]
        groups = [("all_domains", block), *block.groupby("domain"),
                  *((f"cylinder_rate{r}", v) for r, v in cyl.groupby("rate"))]
        for cohort, x in groups:
            for a, b in CONTRASTS:
                if not {a, b}.issubset(x.arm):
                    continue
                for m in (*METRICS, "fluctuation"):
                    value = paired(x, m, "arm", a, b)
                    risk = x.groupby(FILE)[m].mean().groupby("arm").mean()
                    if value:
                        out.append(dict(seed=seed, cohort=cohort, metric=m, arm=a, reference=b,
                                        arm_risk=risk[a], reference_risk=risk[b], **value))
    pd.DataFrame(out).to_csv(HERE / "action_seed_pairs.csv", index=False)
    curve = pd.concat([pd.read_csv(p / "curves.csv") for p in (base, other)])
    curve = curve[curve.scope.eq("all") & curve.arm.isin(LABELS)]
    keys = ["domain", "rate", "arm", "lead"]
    pooled = curve.groupby(keys).mse.mean().reset_index()
    pooled.to_csv(other / "pooled_curves.csv", index=False)
    for (region, rate), data in pooled.groupby(["domain", "rate"]):
        if region in ("source", CYLINDER):
            render(data.pivot(index="lead", columns="arm", values="mse"), LABELS,
                   other / f"pooled_{region}_rate{rate}")


if __name__ == "__main__":
    main()
