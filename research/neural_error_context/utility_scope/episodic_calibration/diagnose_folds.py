"""Compare equal-count cross-fit geometry and retained/held physical results."""
import numpy as np
import pandas as pd

from analyze_alignment import paired
from fit_proposal import CENTER,SCOPES,location
from fit_readout import rows
from readout_data import FIT,VALID,load_data
from score_calibrator import targets
from support_data import HERE


def fold_diagnostics(source):
    table=rows(FIT,source)
    get=lambda k: np.concatenate([source[r][f"{CENTER}_{k}"].numpy() for r in FIT])
    target,norm,prior=(get(k) for k in ("target","norm","risk"))
    samples=[]
    for scope in SCOPES:
        for design in ("blocked","interleaved"):
            folder=location("proposal",scope,42,design)
            a=np.load(folder/"projection_coefficients.npz")["train"]
            folds=pd.read_csv(folder/"train_rows.csv.gz").fold.to_numpy()
            r=(a**2*norm[...,:2]-2*a*target[...,:2]).mean((1,2))
            primary=table.assign(prior=prior,native_delta=r[:,0],derivative_delta=r[:,1],scope=scope,
                                  design=design,fold=folds)
            primary=primary[primary.fold.ge(0)].copy()
            assert np.isfinite(primary.native_delta).all()
            city=primary[primary.domain.eq("numerical_cylinder")].copy()
            city["nearest_training_log_re"]=[
              float(np.min(np.abs(np.log(city.loc[city.fold.ne(f),"group"].astype(float))-np.log(float(g)))))
              for f,g in zip(city.fold,city.group)]
            primary=primary.merge(city[["domain","file","rate","member","origin","nearest_training_log_re"]],
                                  on=["domain","file","rate","member","origin"],how="left",validate="one_to_one")
            samples.append(primary)
    fitted=pd.concat(samples)
    fitted.to_csv(HERE/"oof_case_risk.csv.gz",index=False)
    keys=["scope","design","role","domain","file","group","rate"]
    cols=["native_delta","derivative_delta","prior","nearest_training_log_re"]
    per_file=fitted.groupby(keys)[cols].mean().reset_index()
    per_file.to_csv(HERE/"oof_case_risk_by_file.csv.gz",index=False)
    avg=per_file.groupby(["scope","design","domain"])[cols].mean()
    avg["oof_gain_pct"]=-100*(avg.native_delta+avg.derivative_delta)/avg.prior
    avg.to_csv(HERE/"oof_family_risk.csv")


def learned_diagnostics():
    all_results=[]
    high_tau=[]
    study=[
        ("fit","blocked","",42,"aligned_support","activity_only","misplaced_support"),
        ("fit","interleaved","",42,"aligned_support","activity_only","misplaced_support"),
        ("fit","blocked","terminal",42,"aligned_support","activity_only","misplaced_support"),
        ("fit","interleaved","terminal",42,"aligned_support","activity_only","misplaced_support"),
        ("horizon","blocked","",42,"long_aligned","long_activity","long_misplaced"),
        ("robust","blocked","",42,"risk_robust","risk_mean","risk_energy"),
    ]
    for family,design,checkpoint,seed,arm,equal,place in study:
        for scope in SCOPES:
            f=location(family,scope,seed,design)
            if checkpoint:
                f=f/checkpoint
            tab=pd.read_csv(f/"files.csv.gz")
            by=[("all",tab)] if scope=="all" else [("held",tab[targets(tab,scope)])]
            if scope=="all":
                by += [("numerical_cylinder",tab[tab.domain.eq("numerical_cylinder")]),
                       ("source",tab[tab.domain.eq("source")])]
            for cohort,block in by:
                for ref in (equal,place,"frozen_center","original_proposal","global_oof","adapt_matrix"):
                    if ref in block.arm.unique():
                        for m in ("mse","dynamic","lag1","lag4"):
                            stats=paired(block,m,"arm",arm,ref)
                            all_results.append(dict(family=family,design=design,checkpoint=checkpoint or "selected",
                                   seed=seed,scope=scope,cohort=cohort,arm=arm,reference=ref,metric=m,**stats))
    for seed in (42,7,109):
        tab=pd.read_csv(HERE/f"horizon_cylinder_high_{seed}"/"files.csv.gz")
        high_tau.append(tab[targets(tab,"cylinder_high")])
    source=pd.concat(high_tau,ignore_index=True)
    source.to_csv(HERE/"high_tail_horizon_three_seeds.csv",index=False)
    rows_out=[]
    for seed in (42,7,109,"mean_risk"):
        hold=source if seed=="mean_risk" else source[source.seed.eq(seed)]
        for ref in ("long_misplaced","long_short","long_activity","frozen_center","original_proposal","adapt_matrix"):
            for m in ("mse","dynamic","lag1","lag4","first","late5"):
                rows_out.append(dict(seed=seed,reference=ref,metric=m,
                                     **paired(hold,m,"arm","long_aligned",ref)))
    pd.DataFrame(rows_out).to_csv(HERE/"high_tail_horizon_intervals.csv",index=False)
    pd.DataFrame(all_results).to_csv(HERE/"experiment_comparisons.csv",index=False)


if __name__=="__main__":
    data={r:load_data(r,None) for r in FIT+VALID}
    fold_diagnostics(data)
    learned_diagnostics()
