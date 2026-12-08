"""Compare observation conditioning to matched controls on the same original files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

from acquire_poitiers import sha_file
from conditioned_model import ARMS, CONTEXT_DIM, HISTORY_DIM
from fit_conditioned import ROOT, PREVIOUS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_decoder import fit_table
from score_direction_readout import NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(conditioned="Observed residual conditioning", motion_fingerprint="Matched motion conditioning",
             within_medium_shuffle="Within-medium misplaced conditioning", clock_only="Clock-only conditioning",
             medium_oracle="Known medium diagnostic", source_measured="Measured source",
             source_numerical="Numerical source", source_mixed="Mixed source", frozen="Frozen inverse-MSE")


def logistic(features, target, weight, query):
    a = np.column_stack((features,np.ones(len(features))))
    b = np.column_stack((query,np.ones(len(query))))
    w = weight/weight.sum()

    def objective(theta):
        p = a@theta
        reg = theta.copy()
        reg[-1] = 0
        value = np.dot(w,np.logaddexp(0,p)-target*p) + .015*np.dot(reg,reg)
        gradient = a.T@(w*(expit(p)-target)) + .03*reg
        return value,gradient

    initial = np.zeros(a.shape[1])
    initial[-1] = logit(np.dot(w,target))
    fit = minimize(objective,initial,jac=True,method="L-BFGS-B")
    assert fit.success
    return expit(b@fit.x)


def auc(scores, positive):
    n = positive.sum()
    rank = rankdata(scores)
    return (rank[positive].sum()-n*(n+1)/2)/(n*(len(rank)-n))


def classify(data, out):
    rows = []
    columns = [f"x{k:02}" for k in range(CONTEXT_DIM)]
    for fold, part in data.groupby("fold"):
        train, held = part[part.scope.eq("train")], part[~part.scope.eq("train")]
        values = held[["fold","scope","file","group","boundary","rate","medium","donor_file"]].copy()
        y = train.medium.eq("measured").to_numpy()
        weight = train.groupby(["medium","file"]).rate.transform("count").rdiv(1.).to_numpy()
        for name, use in (("joint",columns),("velocity",columns[:HISTORY_DIM]),("error",columns[HISTORY_DIM:])):
            values[name] = logistic(train[use].to_numpy(),y,weight,held[use].to_numpy())
        rows.append(values)
    report = pd.concat(rows,ignore_index=True)
    report.to_csv(out/"medium_probe.csv",index=False)
    fields = ["joint","velocity","error"]
    files = report.groupby(["scope","medium","file"])[fields].mean().reset_index()
    positive = files.medium.eq("measured").to_numpy()
    score = [dict(feature=key,auc=auc(files[key].to_numpy(),positive),
                  accuracy=files[key].ge(.5).eq(files.medium.eq("measured")).mean()) for key in fields]
    pd.DataFrame(score).to_csv(out/"medium_probe_summary.csv",index=False)
    different = report.file.ne(report.donor_file).rename("different_file")
    report.assign(different_file=different).groupby(["scope","rate"]).different_file.agg(["size","mean"]).to_csv(
        out/"permutation_coverage.csv")


def run(seeds):
    path = ROOT/"score"/"_".join(map(str,seeds))
    path.mkdir(exist_ok=True,parents=True)
    roots = [ROOT/"fits"/str(seed) for seed in seeds]
    coarse, _, _, parents = fit_table()
    keep = ("fine_actual","native","simple_refit","native_neural","history_neural","source_lead_blend",
            "published_fforma6","empirical_replayed")
    source = PREVIOUS/"coverage"
    coverage = checked(source,"physical_leads.csv.gz")
    controls = pd.concat((coverage[coverage.arm.str.startswith("source_")],coarse[coarse.arm.isin(keep)]),ignore_index=True)
    physical = [checked(f,"physical_leads.csv.gz") for f in roots]
    for frame in physical:
        anchor_parity(frame,coverage,"frozen","frozen")
    trial = pd.concat((*physical,controls),ignore_index=True)
    names = set(trial.arm)
    pairs = [(arm,"frozen") for arm in (*ARMS,"source_measured","source_mixed","source_numerical") if arm in names]
    pairs += [("conditioned",n) for n in (*ARMS[1:],*keep,"source_measured","source_mixed","source_numerical") if n in names]
    points = [240,480]
    assert_common(trial)
    table = fit_scores(trial,pairs,points)
    table.to_csv(path/"paired.csv",index=False)
    files = phases(trial)
    files.to_csv(path/"file_scores.csv",index=False)
    files.groupby(["scope","arm","rate","checkpoint"])[list(METRICS)].mean().to_csv(path/"absolute_scores.csv")
    if len(seeds)==1:
        classify(checked(roots[0],"fingerprints.csv.gz"),path)
    else:
        for seed,frame in zip(seeds,physical):
            data = pd.concat((frame,controls),ignore_index=True)
            fit_scores(data,pairs,[480]).to_csv(path/f"seed_{seed}.csv",index=False)
    utility = pd.concat([checked(root,"signed_utility.csv.gz") for root in roots],ignore_index=True)
    key = ["scope","rate","arm","region"]
    cols = ["reference_mse","twice_alignment","energy","updated_mse"]
    utility.groupby([*key,"file"])[cols].mean().groupby(level=[0,1,2,3]).mean().to_csv(path/"signed_utility.csv")
    curves(trial,path,480,{"native","frozen",*ARMS})
    save_receipt(path,"receipt.json",code=sha_file(Path(__file__)),
                 sources={str(f.relative_to(ROOT.parent)):sha_file(f/"receipt.json")
                          for f in (source,*roots,*parents)},new_native_denoises=0,new_confirmation_opened=0)
    focus = table.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
    print(focus[["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    run(cli.parse_args().seeds)
