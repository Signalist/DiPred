"""Summarize the paired history-to-native intervention by seed and original file."""

from pathlib import Path

import pandas as pd

from analyze_alignment import paired
from coverage_splits import CYLINDER
from score_calibrator import METRICS


HERE = Path(__file__).resolve().parent
CONTRASTS = (
    ("native_query", "history_query"), ("native_query", "native_replaced"),
    ("history_query", "history_anchor"), ("native_query", "history_anchor"),
    ("history_query", "legacy_full"), ("native_query", "legacy_full"),
    ("native_query", "ordinary_logit"), ("history_query", "ordinary_logit"),
    ("legacy_full", "legacy_masked"), ("legacy_full", "legacy_anchor"),
)


def main():
    data = pd.concat([pd.read_csv(HERE / d / "files.csv.gz") for d in ("screen", "repeat")])
    out = []
    for seed in [7, 42, 109, "pooled"]:
        selected = data if seed == "pooled" else data[data.seed.eq(seed)]
        for design, block in selected.groupby("design"):
            cyl = block[block.domain.eq(CYLINDER)]
            groups = [*block.groupby("domain"), *((f"rate{r}", x) for r, x in cyl.groupby("rate")),
                      *((f"gap{f}", x) for f, x in cyl.groupby("fold"))]
            for cohort, subset in groups:
                for a, b in CONTRASTS:
                    mask = subset.arm.isin((a, b))
                    scores = subset[mask]
                    if seed == "pooled":
                        good = scores.groupby(["arm", "seed"]).size().unstack("arm").dropna().index
                        scores = scores[scores.seed.isin(good)]
                    if scores.arm.nunique() != 2:
                        continue
                    seeds = sorted(scores.seed.unique())
                    for metric in METRICS:
                        result = paired(scores, metric, "arm", a, b)
                        if result:
                            abs_mse = scores.groupby(["role", "domain", "file", "rate", "arm"])[metric].mean()
                            abs_mse = abs_mse.groupby("arm").mean()
                            out.append(dict(seed=seed, paired_seeds="/".join(map(str, seeds)), design=design,
                                            cohort=cohort, metric=metric, arm=a, reference=b,
                                            arm_risk=abs_mse[a], reference_risk=abs_mse[b], **result))
    pd.DataFrame(out).to_csv(HERE / "query_seed_pairs.csv", index=False)


if __name__ == "__main__":
    main()
