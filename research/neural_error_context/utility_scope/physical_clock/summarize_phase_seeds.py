"""File-level phase controls averaged across the three predeclared seeds."""
import pandas as pd

from analyze_alignment import paired,render
from fit_probe import targets
from phase_inputs import MISPAIRED_SUPPORT
from score_calibrator import METRICS
from shared_directions import HERE

SEEDS=(42,7,109)
REFS=("frozen_center","original_proposal","center_history","center_displaced",
      "temporal_match","center_no_support",MISPAIRED_SUPPORT,"adapt_matrix","ordinary_logit",
      "native","simple_refit","strong_direct","strong_H","empirical","ordinary_ridge")
LABELS={"native":"Native","simple_refit":"SimpleRes","strong_direct":"Strong direct",
        "frozen_center":"Frozen strong state","center_full":"Centred spatial phase",
        "center_mispaired_support":"Spatially displaced support","ordinary_logit":"Ordinary learned combination"}


def figures(scope):
    tables=[]
    for seed in SEEDS:
        folder=HERE/f"phase_{scope}_{seed}"
        tables.append(pd.read_csv(folder/"curves.csv"))
        misplaced=pd.read_csv(folder/"support_pairing"/"curves.csv")
        tables.append(misplaced[misplaced.arm.eq(MISPAIRED_SUPPORT)])
    raw=pd.concat(tables,ignore_index=True)
    raw=raw[raw.domain.isin(("numerical_cylinder","source")) & raw.arm.isin(LABELS)]
    keys=["role","domain","rate","arm","lead"]
    assert raw.groupby(keys).seed.nunique().eq(len(SEEDS)).all()
    curves=raw.groupby(keys).mse.mean().reset_index()
    dest=HERE/"summary_figures"
    dest.mkdir(exist_ok=True)
    curves.to_csv(dest/f"{scope}_curves.csv",index=False)
    for (domain,rate),part in curves.groupby(["domain","rate"]):
        picture=part.pivot(index="lead",columns="arm",values="mse")
        render(picture,LABELS,dest/f"{scope}_{domain}_rate{rate}")


def run():
    full=[]
    physical=[]
    for scope in ("all","cylinder_high"):
        tables=[]
        for seed in SEEDS:
            folder=HERE/f"phase_{scope}_{seed}"
            tables.append(pd.read_csv(folder/"files.csv.gz"))
            misplaced=pd.read_csv(folder/"support_pairing"/"files.csv.gz")
            tables.append(misplaced[misplaced.arm.eq(MISPAIRED_SUPPORT)])
        d=pd.concat(tables,ignore_index=True)
        areas=([("all_development",d),*list(d.groupby("domain"))] if scope=="all"
               else [("held",d[targets(d,scope)])])
        for group,c in areas:
            absolute=c.groupby(["role","domain","rate","file","arm"])[list(METRICS)].mean()
            strata=absolute.groupby(level=["role","domain","rate","arm"])
            risk=strata.mean().join(strata.size().rename("trajectories")).reset_index()
            physical.append(risk.assign(scope=scope,cohort=group))
            for k in (42,7,109,"mean_risk"):
                v=c if k=="mean_risk" else c[c.seed.eq(k)]
                for arm in REFS:
                    if arm in v.arm.unique():
                        for metric in METRICS:
                            q=paired(v,metric,"arm","center_full",arm)
                            full.append(dict(scope=scope,cohort=group,seed=k,arm="center_full",
                                             reference=arm,metric=metric,**q))
        figures(scope)
    pd.DataFrame(full).to_csv(HERE/"phase_seed_intervals.csv",index=False)
    pd.concat(physical,ignore_index=True).to_csv(HERE/"phase_physical_mse.csv",index=False)


if __name__=="__main__":
    run()
