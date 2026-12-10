"""Stratify the matched Native query comparison by observed activity within geometry."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_additive_history_query import ALT,HERE,OUT as FIT
from fit_additive_support import ARM
from fit_phase import GZIP,save,trusted
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import CACHE,OUT as BRIDGE
from score_blend import read
from score_mixed_piv import scope_folds

OUT=HERE/"query_conditions"
SCOPES=("source_released","measured_original","measured_expanded")


def descriptors(meta,x,signed):
    collapse=(1,2,3,4)
    amplitude=x.square().mean(collapse).sqrt().clamp_min(1e-8)
    return pd.DataFrame(dict(input_sha256=meta.input_sha256,
          relative_observed_motion=(x.diff(dim=2).square().mean(collapse).sqrt()/amplitude).numpy(),
          relative_observed_backtest=(signed.square().mean(collapse).sqrt()/amplitude).numpy()))


def score(meta,raw):
    a=raw[raw.arm.isin((ARM,ALT)) & raw.checkpoint.eq(1440)]
    a=a.groupby(["domain","panel","file","rate","input_sha256","arm"]).mse.mean().unstack("arm").reset_index()
    a=a.merge(meta,on="input_sha256",validate="one_to_one")
    assert np.isfinite(a.select_dtypes(include="number")).all().all()
    selected=a[a.domain.isin(("numerical_controlled_cylinder","real_controlled_cylinder"))].copy()
    results=[]
    fields=("relative_observed_motion","relative_observed_backtest")
    index=["domain","panel","rate"]
    rng=np.random.default_rng(1939412)
    for column in fields:
        cut=selected.groupby(index)[column].transform("median")
        selected[column+"_higher"]=selected[column]>cut
        for loc,t in selected.groupby(index+[column+"_higher"]):
            f=t.groupby("file")[[ARM,ALT]].mean().to_numpy()
            take=rng.integers(len(f),size=(8000,len(f)))
            boot=f[take].mean(axis=1)
            av=f.mean(0)
            lo,hi=np.quantile(100*(1-boot[:,0]/boot[:,1]),[.025,.975])
            results.append(dict(zip(index,loc[:-1]),variable=column,higher=loc[-1],
                                files=len(f),windows=len(t),direction_gain_pct=100*(1-av[0]/av[1]),
                                original_bootstrap_lo=lo,original_bootstrap_hi=hi))
    return selected,pd.DataFrame(results)


def run():
    row,raw,source=data("source")
    a=trusted(BRIDGE,"roster.csv.gz")
    file=CACHE/a["cache"]
    assert digest(file)==a["cache_sha256"]
    piv=torch.load(file,map_location="cpu",weights_only=True)["raw"]
    meta=pd.read_csv(BRIDGE/"roster.csv.gz")
    inputs=pd.concat((descriptors(row,raw["x"],raw["signed"]),descriptors(meta,piv["x"],piv["signed"])))
    assert not inputs.input_sha256.duplicated().any()
    frames=[]
    for scope in SCOPES:
        for fold in scope_folds(scope):
            frames.append(read(FIT/str(fold)/scope,"physical_leads.csv.gz"))
    raw_views=pd.concat(frames,ignore_index=True)
    matched,effects=score(inputs,raw_views)
    OUT.mkdir(exist_ok=True)
    matched.to_csv(OUT/"window_pairs.csv.gz",index=False,compression=GZIP)
    effects.to_csv(OUT/"stratum_paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),numeric_source=source,measured_source=digest(BRIDGE/"receipt.json"),
         contrast="lawful_descriptor_strata_for_an_already_fit_control",seed=42,updates=0,
         overlap_of_files_between_strata_allowed=True,selected_geometry="controlled_cylinder",
         new_native_denoises=0,new_confirmation_opened=0)
    print(effects.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
