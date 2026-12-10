"""Audit conditional utility ranking and render complete physical query comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

from build_action_folds import HERE, OUT as ACTIONS

OUT=HERE/"analysis"
PROBE=HERE/"probe"
QUERY=HERE/"derivative_query"
FIXED=HERE.parent/"early_residual_transition"/"history_score"


def held_rank():
    trusted(ACTIONS,"moments.csv.gz")
    raw=pd.read_csv(ACTIONS/"moments.csv.gz")
    group=["fold","input_sha256","band"]
    target=raw[group+["alignment","obs_scale"]]
    parts=[]
    for where in sorted(PROBE.glob("core*_test*")):
        trusted(where,"held_signed_alignment.csv.gz")
        terms=pd.read_csv(where/"held_signed_alignment.csv.gz")
        terms["fold"]=int(where.name[4])
        parts.append(terms.merge(target,on=group,validate="many_to_one"))
    tab=pd.concat(parts,ignore_index=True)
    tab["realized_net"]=2*tab.alignment-tab.energy
    tab["estimated_net"]=2*tab.estimate*tab.obs_scale*np.sqrt(tab.energy)-tab.energy
    choose=["domain","panel","scope","file","band","arm"]
    rows=[]
    # Ordering pairs of neighboring windows is a probe. All aggregation is
    # over original records, never over the pair count as an effective n.
    for keys,p in tab.groupby(choose):
        energy=p.energy.to_numpy().clip(min=1e-25)
        first,second=np.triu_indices(len(p),1)
        eligible=np.abs(np.log(energy[first]/energy[second]))<=.5
        first,second=first[eligible],second[eligible]
        target=p.realized_net.to_numpy()
        estimate=p.estimated_net.to_numpy()
        real=target[first]-target[second]
        rank=estimate[first]-estimate[second]
        same=np.sign(real)*np.sign(rank)
        if len(same):
            rows.append(dict(zip(choose,keys),pairs=len(same),rank_fraction=.5*(1+same.mean())))
    values=pd.DataFrame(rows)
    values.to_csv(OUT/"energy_matched_ranking_rotations.csv.gz",index=False,compression=GZIP)
    groups=["domain","panel","band","arm"]
    result=values.groupby([*groups,"file"])[["pairs","rank_fraction"]].mean()
    result.to_csv(OUT/"energy_matched_ranking_files.csv",index=True)
    report=result.groupby(level=groups).rank_fraction.agg(["mean","size"]).reset_index()
    report.to_csv(OUT/"energy_matched_ranking_summary.csv",index=False)
    print(report.groupby(["domain","panel","arm"])["mean"].mean().unstack().round(3).to_string())


def curves():
    trusted(QUERY,"curves.csv")
    trusted(FIXED,"curves.csv")
    a=pd.read_csv(QUERY/"curves.csv")
    b=pd.read_csv(FIXED/"curves.csv")
    keep=["native","simple_refit","signed_selector","history_staged"]
    full=pd.concat((a,b[b.arm.isin(keep)]),ignore_index=True)
    keys=["domain","panel","lead","arm"]
    assert not full.duplicated(keys).any()
    full.to_csv(OUT/"curves.csv",index=False)
    labels=dict(native="Native DiPred",simple_refit="SimpleRes",history_staged="History-only staged",
                causal_direct="Strong staged direct",early_axis_scalar="Learned first + scalar",
                native_differences="Direct + Native differences",history_differences="Direct + history differences",
                issued_point_differences="Direct + issued point differences")
    for (d,p),group in full.groupby(keys[:2]):
        if d=="source":
            continue
        wide=group.pivot(index="lead",columns="arm",values="mse")
        assert wide.index.to_list()==list(range(1,21))
        render(wide,{a:b for a,b in labels.items() if a in wide},OUT/f"{d}_{p}")
    for file in OUT.glob("*.png"):
        assert Image.open(file).size==(1500,600)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    held_rank()
    curves()
    save(OUT,code=digest(Path(__file__)),actions=digest(ACTIONS/"receipt.json"),probe=digest(PROBE/"receipt.json"),
         query=digest(QUERY/"receipt.json"),updates=0,new_native_denoises=0,new_confirmation_opened=0)
