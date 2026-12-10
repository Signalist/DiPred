"""Compute across-seed paired temporal-coverage contrasts."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_temporal_coverage import OUT
from regime_data import CENTER, HISTORY
from score_additional import EXPERIMENTS, LABELS
from score_components import checked
from score_views import save

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 7, 109)
BASELINES = (CENTER, HISTORY, "source_history", "native", "simple_refit", "strong_direct", "empirical")


def run():
    paths = [OUT / str(seed) for seed in SEEDS]
    data = pd.concat([checked(p, "physical_leads.csv.gz") for p in paths], ignore_index=True)
    arms = EXPERIMENTS["temporal_coverage"]
    comparisons = [(arm, base) for arm in arms for base in BASELINES]
    comparisons.extend((variant, reference) for variant, reference in (
        ("mixed_signed", "expanded_signed"), ("mixed_blank", "expanded_blank"),
        ("middle_signed", "expanded_signed"), ("middle_blank", "expanded_blank"),
        ("mixed_signed", "mixed_blank"), ("middle_signed", "middle_blank"),
        ("mixed_signed", "middle_signed"), ("mixed_blank", "middle_blank"),
    ))
    fit = {str(s): sha_file(p / "receipt.json") for s, p in zip(SEEDS, paths)}
    names = {**LABELS, **arms}
    names.pop("expanded_source_two")
    result = save(ROOT / "temporal_score", data, comparisons, names, dict(fits=fit, code=sha_file(__file__)))
    subjects = ("mixed_signed", "mixed_blank", "middle_signed")
    columns = ["scope", "arm", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]
    q = result.query("rate == 0 & checkpoint == 480 & view == 'full' & metric == 'mse'")
    print(q[q.arm.isin(subjects) & q.reference.isin(("expanded_signed", "expanded_blank", "mixed_blank", "source_history"))]
          [columns].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
