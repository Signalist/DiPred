"""Aggregate same-file risk across seeds without treating seeds as trajectories."""
import pandas as pd

from analyze_alignment import paired
from fit_probe import targets
from shared_directions import HERE
from score_calibrator import METRICS

SEEDS=(42,7,109)


def summary():
    sections=[]
    for scope in ("all","cylinder_high"):
        files=pd.concat([pd.read_csv(HERE/f"fit_{scope}_{seed}"/"files.csv.gz") for seed in SEEDS],
                        ignore_index=True)
        if scope=="all":
            groups=[("all_development",files),*list(files.groupby("domain"))]
        else:
            groups=[("held",files[targets(files,scope)])]
        for cohort,data in groups:
            for seed in (*SEEDS,"mean_risk"):
                records=data if seed=="mean_risk" else data[data.seed.eq(seed)]
                for arm in ("frame","motion_axis","motion_coeff","motion_both"):
                    for ref in ("frame","frozen_center","original_proposal","adapt_matrix"):
                        if ref==arm:
                            continue
                        for metric in METRICS:
                            a=paired(records,metric,"arm",arm,ref)
                            if a:
                                sections.append(dict(scope=scope,cohort=cohort,seed=seed,arm=arm,
                                    reference=ref,metric=metric,**a))
    pd.DataFrame(sections).to_csv(HERE/"clock_seed_intervals.csv",index=False)


if __name__=="__main__":
    summary()
