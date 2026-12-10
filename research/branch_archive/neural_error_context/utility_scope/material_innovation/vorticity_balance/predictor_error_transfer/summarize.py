"""Build file-paired donor comparisons and plots with all twenty forecast leads."""

from fit_driven import BASE, OUT as DRIVEN

import argparse

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_aux_pair import ROOT
from fit_horizon_state import verify
from score_components import checked

REFERENCES = {"native":"Native DiPred","simple_refit":"SimpleRes","strong_direct":"Strong direct",
              "empirical":"Empirical combination"}
DISPLAY = {
    "shared_fit": {"orthogonal_common":"Orthogonal common error","single_auxiliary":"Single auxiliary error",
                   "matched_motion":"Matched motion","reordered_common":"Age-mismatched common error"},
    "prefix_adaptation": {"issued_context":"Issued-context training","clean_context":"Clean-context training",
                          "direct_history":"Matched direct history"},
    "lead_partition": {"separate_first":"Separate lead-one head","separate_middle":"Separate lead-11 head",
                       "issued_context":"Shared issued-context head"},
}
DONORS = (("cross_only","within"),("cross_matched","within"),("shared","within"),
          ("orthogonal_shared","within"),("orthogonal_shared","observed_motion"),
          ("orthogonal_shared","cross_matched"))


def paired_donors():
    variants = {"observed":ROOT/"prequential_cross"/"transfer_by_window.csv.gz",
                "source_risk_matched":ROOT/"risk_match"/"by_window.csv.gz"}
    rows = []
    rng = np.random.default_rng(18622)
    key = ["split","medium","recipient","group","file"]
    for desc,path in variants.items():
        verify(path.parent)
        data = pd.read_csv(path)
        data = data.groupby([*key,"donor"])[["mse","base_mse"]].mean()
        gain = (100*(1-data.mse/data.base_mse)).unstack("donor")
        assert gain.notna().all().all()
        for (split,medium,recipient),sample in gain.groupby(level=key[:3]):
            for a,b in DONORS:
                difference = sample[a]-sample[b]
                grouped = difference.groupby(level="group")
                total,count = grouped.sum().to_numpy(),grouped.size().to_numpy()
                draws = rng.integers(0,len(count),size=(4000,len(count)))
                lower,upper = np.quantile(total[draws].sum(1)/count[draws].sum(1),[.025,.975])
                rows.append(dict(variant=desc,split=split,medium=medium,recipient=recipient,donor=a,reference=b,
                                 gain_difference_pp=difference.mean(),group_lo=lower,group_hi=upper,
                                 files=len(difference),groups=len(count)))
    target = ROOT/"donor_pairing"
    target.mkdir(exist_ok=True)
    scores = target/"paired.csv"
    pd.DataFrame(rows).to_csv(scores,index=False)
    write(target/"receipt.json",dict(code=sha_file(__file__),products={scores.name:sha_file(scores)},
                                    inputs={label:sha_file(path) for label,path in variants.items()}))


def full_leads(table,labels):
    key = ["scope","file","boundary","rate","arm"]
    subset = table[table.arm.isin(labels)]
    assert not subset.duplicated([*key,"lead"]).any()
    summary = subset.groupby(key).lead.agg(["size","min","max"])
    assert summary.eq({"size":20,"min":1,"max":20}).all().all()
    per_file = subset.groupby(["scope","rate","arm","file","lead"]).mse.mean()
    return per_file.groupby(level=["scope","rate","arm","lead"]).mean()


def forecast_curves(experiment,seed):
    labels = {**REFERENCES,BASE:"Frozen strong blend",**DISPLAY[experiment]}
    source = ROOT/experiment
    if experiment!="lead_partition":
        source /= str(seed)
    scores = checked(source,"physical_leads.csv.gz")
    baseline_path = DRIVEN/"42_240"
    official = checked(baseline_path,"physical_leads.csv.gz")
    earlier = official[official.arm.isin(REFERENCES)]
    ix = ["scope","file","boundary","rate","lead"]
    paired = scores[scores.arm.eq(BASE)][ix].sort_values(ix).reset_index(drop=True)
    for arm in earlier.arm.unique():
        pd.testing.assert_frame_equal(paired,earlier[earlier.arm.eq(arm)][ix].sort_values(ix).reset_index(drop=True))
    provenance = dict(fits=sha_file(source/"receipt.json"),baseline=sha_file(baseline_path/"receipt.json"))
    shared = pd.DataFrame()
    if experiment=="lead_partition":
        prior = ROOT/"prefix_adaptation"/str(seed)
        shared = checked(prior,"physical_leads.csv.gz").query('arm=="issued_context"')
        provenance["shared_fit"] = sha_file(prior/"receipt.json")
    ordered = []
    target = source/"figures"
    target.mkdir(exist_ok=True)
    for checkpoint in (120,240):
        now = scores[scores.checkpoint.isin((0,checkpoint))]
        additions = [shared[shared.checkpoint.eq(checkpoint)]] if len(shared) else []
        table = full_leads(pd.concat((now,earlier,*additions),ignore_index=True),labels)
        for (scope,rate),group in table.groupby(level=["scope","rate"]):
            fields = group.droplevel(["scope","rate"]).unstack("arm")
            assert set(fields.columns)==set(labels)
            render(fields,labels,target/f"{scope}_rate{rate}_step{checkpoint}")
            ordered.append(fields.reset_index().assign(scope=scope,rate=rate,checkpoint=checkpoint))
    curves = target/"curves.csv"
    table = pd.concat(ordered,ignore_index=True)
    table.to_csv(curves,index=False)
    pictures = sorted(target.glob("*.png"))
    assert len(pictures)==16
    for path in pictures:
        with Image.open(path) as image:
            assert image.size==(1500,600),path
    summary = target/"absolute_mse.csv"
    table.drop(columns="lead").groupby(["scope","rate","checkpoint"],as_index=False).mean().to_csv(summary,index=False)
    write(target/"receipt.json",dict(code=sha_file(__file__),**provenance,
                                    products={p.name:sha_file(p) for p in (*pictures,curves,summary)}))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--experiment",choices=tuple(DISPLAY),nargs="+",default=tuple(DISPLAY))
    cli.add_argument("--seed",type=int,default=42)
    args = cli.parse_args()
    paired_donors()
    for item in args.experiment:
        forecast_curves(item,args.seed)
