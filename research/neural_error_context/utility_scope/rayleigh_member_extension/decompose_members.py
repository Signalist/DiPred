"""Check whether added-member gains arise from better direction or lower correction energy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from context_data import SEEDS
from fit_members import HERE, STATE
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_members import KEY


def run(seeds,out):
    out.mkdir(exist_ok=True)
    case = [*KEY,"seed"]
    keys = [*case,"checkpoint","arm"]
    scored = []
    for seed in seeds:
        q = HERE/f"fits_{seed}"
        for table in ("physical_leads.csv.gz","references.csv.gz"):
            trusted(q,table)
        refs = pd.read_csv(q/"references.csv.gz",usecols=[*case,"arm","mse"])
        base = refs[refs.arm.eq("frozen_point")].groupby(case).mse.mean()
        choices = refs[refs.arm.isin(("native","strict_history"))].groupby([*case,"arm"]).mse.mean().unstack("arm")
        bank = pd.read_csv(q/"physical_leads.csv.gz",usecols=[*keys,"side","mse","dot","energy","dynamic","mean_field"])
        bank = bank[bank.side.isin(("old_full","expanded_full")) & bank.arm.isin(STATE)]
        wide = bank.groupby([*keys,"side"]).mean().unstack("side")
        assert not wide.isna().any().any()
        a,b = (wide.xs(tag,axis=1,level="side") for tag in ("old_full","expanded_full"))
        meta = a.reset_index()[keys].copy()
        keep = meta.set_index(case).index
        anchor = base.loc[keep].to_numpy()
        winners = choices.loc[keep]
        meta["native_wins"] = winners.native.to_numpy()<winners.strict_history.to_numpy()
        meta["native_beats_anchor"] = winners.native.to_numpy()<anchor
        np.testing.assert_allclose(anchor,a.mse+2*a["dot"]-a.energy,rtol=2e-5,atol=2e-8)
        np.testing.assert_allclose(anchor,b.mse+2*b["dot"]-b.energy,rtol=2e-5,atol=2e-8)
        terms = {"gain":a.mse-b.mse,"twice_alignment":2*(b["dot"]-a["dot"]),"energy_saved":a.energy-b.energy,
                 "mean_gain":a.mean_field-b.mean_field,"dynamic_gain":a.dynamic-b.dynamic}
        for name,value in terms.items():
            meta[name] = value.to_numpy()
        meta["anchor"] = anchor
        scored.append(meta)
    table = pd.concat(scored,ignore_index=True)
    columns = [*terms,"anchor"]
    dims = ["domain","panel","checkpoint","arm"]
    label = [("all",table),("native_wins",table[table.native_wins]),("history_wins",table[~table.native_wins]),
             ("native_beats_anchor",table[table.native_beats_anchor])]
    output = []
    for name,group in label:
        files = group.groupby([*dims,"file"])[columns].mean()
        values = 100*files.groupby(level=dims)[list(terms)].mean().div(files.groupby(level=dims).anchor.mean(),axis=0)
        output.append(values.assign(scope=name,files=files.groupby(level=dims).size()).reset_index())
    table.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    pd.concat(output,ignore_index=True).to_csv(out/"decomposition.csv",index=False)
    save(out,code=digest(Path(__file__)),fits={j:digest(HERE/f"fits_{j}"/"receipt.json") for j in seeds},
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    p.add_argument("--output",type=Path,default=HERE/"decomposition")
    a = p.parse_args()
    run(a.seeds,a.output)
