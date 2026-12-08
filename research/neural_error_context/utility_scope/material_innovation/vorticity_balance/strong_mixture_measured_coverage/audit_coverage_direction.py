"""Use frozen signed moments to isolate energy and direction effects of training coverage."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_coverage_density import OUT, ROOT
from fit_horizon_state import save_receipt
from score_components import checked
from score_coverage import compare
from score_grouped import grouped_bounds

MEASURES = ["reference_mse","twice_alignment","action_energy","corrected_mse"]
UNIT = ["scope","fold","file","group","boundary","rate","seed"]
EPS = 1e-15


def metrics(terms):
    arms = ["sparse_paired_error","dense_paired_error","sparse_direct","dense_direct"]
    x = terms.pivot(index=UNIT+["lead"],columns="arm",values=MEASURES)
    base = x.reference_mse[arms[0]]
    for arm in arms:
        np.testing.assert_allclose(x.reference_mse[arm],base,rtol=3e-6,atol=1e-9)
    derived = {"issued_experts": base}
    for arm in arms:
        a, e = x.twice_alignment[arm], x.action_energy[arm]
        by = [base.index.get_level_values(k) for k in UNIT]
        top = a.groupby(by).transform("sum")
        denom = e.groupby(by).transform("sum").clip(lower=EPS)
        coeff = (top/(2*denom)).clip(lower=0)
        lead_gain = (a/(2*e.clip(lower=EPS))).clip(lower=0)
        derived[arm] = x.corrected_mse[arm]
        derived[arm+"_window_oracle"] = base-coeff*a+coeff.pow(2)*e
        derived[arm+"_lead_oracle"] = base-lead_gain*a+lead_gain.pow(2)*e
        if arm.startswith("dense_"):
            target = x.action_energy[arm.replace("dense_","sparse_",1)]
            equal = (target/e.clip(lower=EPS))**.5
            derived[arm+"_matched_energy"] = base-equal*a+equal.pow(2)*e
    return pd.DataFrame(derived).reset_index()


def paired(raw):
    available = sorted(set(raw)-set(UNIT)-{"lead"})
    frames = (("full",raw),("first",raw[raw.lead.eq(1)]),("2–20",raw[raw.lead.gt(1)]))
    output = []
    for region, piece in frames:
        keep = ["scope","group","file","rate"]
        summary = piece.groupby(keep)[available].mean().reset_index()
        for scope, read in summary.groupby("scope"):
            keys = ["domain","group","file","clock"]
            read = read.rename(columns={"scope":"domain","rate":"clock"}).melt(
                id_vars=keys,var_name="label",value_name="mse")
            for name in available:
                if name == "issued_experts":
                    continue
                measures,n = grouped_bounds(read,"mse",name,"issued_experts")
                for r in compare(read,"mse",name,"issued_experts"):
                    if r["domain"] != "macro":
                        output.append(dict(scope=scope,region=region,arm=name,groups=n,
                                           group_lo=measures[0,r["rate"]],group_hi=measures[1,r["rate"]],**r))
    return pd.DataFrame(output)


def run(seeds):
    folders = [OUT/str(s) for s in seeds]
    terms = pd.concat([checked(k,"signed_leads.csv.gz") for k in folders],ignore_index=True)
    assert terms.checkpoint.eq(480).all()
    np.testing.assert_allclose(terms.reference_mse-terms.twice_alignment+terms.action_energy,
                               terms.corrected_mse,rtol=3e-6,atol=2e-9)
    data = metrics(terms)
    dst = ROOT/("directional_"+"_".join(map(str,seeds)))
    dst.mkdir(exist_ok=True)
    p = paired(data)
    p.to_csv(dst/"paired.csv",index=False)
    data.to_csv(dst/"physical_leads.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    save_receipt(dst,"receipt.json",code=sha_file(Path(__file__)),
                 fits={str(s):sha_file(path/"receipt.json") for s,path in zip(seeds,folders)},
                 truth_assisted=[col for col in data if col.endswith("_oracle")],
                 new_native_denoises=0,new_confirmation_opened=0)
    print(p.query("scope=='measured_original' and rate==0 and region=='full'")[
        ["arm","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,choices=(42,7,109),nargs="+",default=[42])
    run(cli.parse_args().seeds)
