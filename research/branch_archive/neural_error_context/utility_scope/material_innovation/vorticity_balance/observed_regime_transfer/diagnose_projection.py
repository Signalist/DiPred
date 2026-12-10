"""Separate sign, amplitude and oracle resolution using the saved orthogonal probe fields."""
import numpy as np
import pandas as pd

from acquire_poitiers import sha_file,write
from fit_regime_probe import OUT as PROBE, STEPS
from regime_data import ROOT
from score_components import checked

OUT=ROOT/"projection_diagnostic"
W=["file","boundary","rate","group"]
WHERE=["time_block","tile_y","tile_x"]


def aggregate(table,out,variant,p):
    a=table.actual
    result=table[W+["direction"]].assign(change=2*a*p-p**2).groupby(
        W+["direction"],as_index=False).change.mean()
    out.append(result.assign(variant=variant))


def main():
    fit=PROBE/"42"
    t=checked(fit,"signed_tiles.csv.gz")
    a=t[t.checkpoint.eq(STEPS[-1])&t.arm.eq("signed")].copy()
    y=a.actual
    pred=a.prediction
    directions=W+["direction"]
    out=[]
    for label,extra in (("oracle_one_unit_per_window",[]),("oracle_time_blocks",WHERE[:1]),
                        ("oracle_space_cells",WHERE[1:]),("oracle_all_tiles",WHERE)):
        best=a.groupby(directions+extra).actual.transform("mean")
        aggregate(a,out,label,best*a.valid)
    sy=np.sign(y)
    aggregate(a,out,"actual_signed_head",pred)
    aggregate(a,out,"truth_solver_sign_plus_learned_amplitude",pred.abs()*sy)
    aggregate(a,out,"learned_sign_plus_truth_solver_amplitude",y.abs()*np.sign(pred))
    dot=a.assign(dot=y*pred,norm=pred.pow(2)).groupby(W)
    scale=(dot.dot.transform("mean")/dot.norm.transform("mean").clip(lower=1e-12)).clip(0,2)
    aggregate(a,out,"truth_solver_window_scale",scale*pred)
    fields=pd.concat(out,ignore_index=True)
    archived=checked(fit,"physical_leads.csv.gz")
    b=archived[archived.arm.eq("full_ensemble")].groupby(W,as_index=False).mse.mean().rename(columns={"mse":"base"})
    t=fields.merge(b,on=W,validate="many_to_one")
    t.to_csv(OUT/"by_window.csv",index=False)
    v=t.groupby(["variant","rate","direction","file"],as_index=False)[["change","base"]].mean()
    z=v.groupby(["variant","rate","direction"],as_index=False)[["change","base"]].mean()
    z["gain_pct"]=100*z.change/z.base
    summary=z.groupby(["variant","direction"],as_index=False)[["change","base","gain_pct"]].mean()
    summary.to_csv(OUT/"summary.csv",index=False)
    z.to_csv(OUT/"by_rate.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(fit/"receipt.json"),seed=42,
        new_native_denoises=0,new_confirmation_opened=0,truth_diagnostic_only=True,
        products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(summary.round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    main()
