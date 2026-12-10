"""Attribute learned point-risk differences to error alignment and correction energy."""
import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_pair_state import ROOT
from score_components import checked
from score_external import GZIP

METRICS=["reference_mse","updated_mse","twice_alignment","energy"]


def run(role,seeds):
    paths=[ROOT/"fits"/f"{role}_{seed}" for seed in seeds]
    split=pd.concat([checked(path,"signed_utility.csv.gz") for path in paths],ignore_index=True)
    key=["scope","file","group","boundary","seed","rate","region","checkpoint"]
    block=split.set_index(key+["arm"])[METRICS].unstack("arm")
    truth=block.xs("pair_aligned",axis=1,level="arm")
    rows=[]
    for k in ("pair_mse","pair_wrong","pair_motion","pair_history_query"):
        other=block.xs(k,axis=1,level="arm")
        assert truth.index.equals(other.index)
        b=truth.reference_mse
        np.testing.assert_allclose(b,other.reference_mse,atol=1e-9,rtol=1e-5)
        delta=pd.DataFrame(dict(base=b,net=other.updated_mse-truth.updated_mse,
                                delta_alignment=truth.twice_alignment-other.twice_alignment,
                                delta_energy=truth.energy-other.energy,
                                center_difference=other.reference_mse-b)).reset_index()
        np.testing.assert_allclose(delta.net,delta.delta_alignment-delta.delta_energy+
                                     delta.center_difference,rtol=1e-5,atol=1e-8)
        rows.append(delta.assign(control=k))
    merged=pd.concat(rows,ignore_index=True)
    out=ROOT/"gain_breakdown"/(f"{role}_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True,parents=True)
    merged.to_csv(out/"per_window.csv.gz",index=False,compression=GZIP)
    dims=["scope","rate","region","checkpoint","control"]
    vals=["base","net","delta_alignment","delta_energy"]
    original=merged.groupby(dims+["file","seed"])[vals].mean().groupby(level=dims+["file"]).mean()
    summary=original.groupby(level=dims).mean()
    summary.assign(net_pct=100*summary.net/summary.base,alignment_pct=100*summary.delta_alignment/summary.base,
                   energy_pct=100*summary.delta_energy/summary.base).to_csv(out/"by_file.csv")
    grads=[]
    for seed,path in zip(seeds,paths):
        for where in sorted(path.glob("*/*/gradient_comparison.csv")):
            gradients=checked(where.parent,where.name)
            grads.append(gradients.assign(arm=where.parent.name,fold=int(where.parent.parent.name),seed=seed,
                                         weighted_norm_ratio=gradients.weighted_pair_gradient/
                                         gradients.mse_gradient.clip(lower=1e-20)))
    pd.concat(grads,ignore_index=True).to_csv(out/"gradient_summary.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),references={str(p.relative_to(ROOT)):sha_file(p/"receipt.json")
                                                                      for p in paths},
                 new_native_denoises=0,new_confirmation_opened=0)
    print(pd.read_csv(out/"by_file.csv").query("scope=='measured_original' and checkpoint==960 and region=='whole'")
          [["rate","control","net_pct","alignment_pct","energy_pct"]].round(5).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    cli.add_argument("--seeds",type=int,nargs="+",default=[42])
    a=cli.parse_args()
    run(a.role,a.seeds)
