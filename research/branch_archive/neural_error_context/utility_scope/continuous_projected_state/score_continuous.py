"""Report physical risk, matched controls and temporal-transition costs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from continuous_head import MODES
from fit_block_state import OUT as HIGH,SEEDS
from fit_continuous import HERE,OUT as FIT
from fit_isolated import OUT as ISOLATED
from fit_phase import GZIP,points,save,trusted
from kinematics_data import digest
from isolated_head import MODES as ENDPOINT_MODES
from replay_slow_anchor import OUT as PRIOR
from score_phase import pairs

METRICS = ("mse","dynamic","mean_field","first","early5","late5","lag1","lag4","fluctuation","fluct_corr")
BASE = ("native","simple_refit","strict_history","strong_direct","prior_odd","prior_final","constant_blend",
        "projected_temporal_smooth","history_endpoint","native_endpoint","fforma6","empirical","past_mean","persistence",
        "signed_selector","block_signed_parallel","block_signed_recurrent","block_motion_recurrent","fast_signed_recurrent")
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","strict_history":"Strict history",
           "signed_selector":"Frozen selector","block_signed_parallel":"Block-based signed parallel",
           "signed_parallel":"Continuous signed parallel","signed_recurrent":"Continuous signed recurrence",
           "motion_parallel":"Continuous motion parallel","boundary_parallel":"Continuous signed boundary state",
           "history_query_parallel":"Continuous history query","boundary_motion":"Continuous motion boundary state",
           "endpoint_whole":"Separate first mode, whole-window readout","endpoint_local":"Separate first mode, local readout"}
KEYS = ["phase","domain","panel","role","file","member","origin","rate","input_sha256","lead"]


def tables(seeds,steps):
    core = FIT if steps==480 else HERE/f"budget_{steps}"
    locations = {name:core for name in MODES}
    if steps==480:
        locations.update({name:ISOLATED for name in ENDPOINT_MODES})
    modes = [name for name,root in locations.items() if all((root/str(seed)/"receipt.json").is_file() and
             (root/str(seed)/f"{name}_physical.csv.gz").is_file() for seed in seeds)]
    assert modes
    base = HIGH/"42"
    trusted(base,"references.csv.gz")
    trusted(PRIOR,"physical_leads.csv.gz")
    trusted(PRIOR,"selector_physical_leads.csv.gz")
    constant = pd.read_csv(base/"references.csv.gz",low_memory=False)
    selector = pd.read_csv(PRIOR/"selector_physical_leads.csv.gz",low_memory=False)
    prev = pd.read_csv(PRIOR/"physical_leads.csv.gz",low_memory=False).assign(arm=lambda q:q.arm.map({
        "slow_signed_parallel":"block_signed_parallel","slow_signed_recurrent":"block_signed_recurrent",
        "slow_motion_recurrent":"block_motion_recurrent","signed_recurrent":"fast_signed_recurrent"}))
    assert prev.arm.notna().all()
    actual,refs,energy,edges,fingerprints = [],[],[],[],{}
    for seed in seeds:
        fingerprints[seed] = {str(root.relative_to(HERE)):digest(root/str(seed)/"receipt.json")
                              for root in {locations[m] for m in modes}}
        refs.append(pd.concat((constant.assign(seed=seed),selector.assign(seed=seed),prev[prev.seed.eq(seed)]),ignore_index=True))
        for mode in modes:
            local = locations[mode]/str(seed)
            for name,container in (("physical",actual),("components",energy),("edges",edges)):
                file = f"{mode}_{name}.csv.gz"
                trusted(local,file)
                container.append(pd.read_csv(local/file,low_memory=False))
    result = [pd.concat(g,ignore_index=True) for g in (actual,refs,energy,edges)]
    for frame in result[:2]:
        count = frame.groupby([*KEYS[:-1],"arm","seed","checkpoint"],dropna=False).lead.agg(["min","max","size","nunique"])
        assert count.eq({"min":1,"max":20,"size":20,"nunique":20}).all().all()
    return (*result,modes,fingerprints)


def compare(raw,refs,modes,folder):
    stages = sorted(raw.checkpoint.unique())
    all_results = pd.concat((points(raw),*[points(refs.assign(checkpoint=j)) for j in stages]),ignore_index=True)
    all_results.to_csv(folder/"windows.csv.gz",index=False,compression=GZIP)
    group = ["domain","panel","checkpoint","seed"]
    rows = pd.concat((all_results.assign(seed=all_results.seed.astype(str)),all_results.assign(seed="mean_seed")),ignore_index=True)
    files = rows.groupby([*group,"arm","file"])[list(METRICS)].mean()
    files.reset_index().to_csv(folder/"files.csv.gz",index=False,compression=GZIP)
    files.groupby(level=[*group,"arm"]).mean().reset_index().to_csv(folder/"absolute.csv",index=False)
    rng = np.random.default_rng(630284)
    results = []
    for keys,g in files.groupby(level=group):
        w = g.droplevel(group)
        for mode in modes:
            a = w.xs(mode,level="arm")
            for ref in (*BASE,*modes):
                if mode==ref:
                    continue
                b = w.xs(ref,level="arm")
                assert a.index.equals(b.index)
                for metric in METRICS[:8]:
                    z = pairs(a,b,metric,rng)
                    if z:
                        results.append(dict(zip(group,keys),arm=mode,reference=ref,metric=metric,**z))
    q = pd.DataFrame(results)
    q.to_csv(folder/"paired.csv",index=False)
    return q


def diagnostics(components,edges,folder):
    dimensions = ["domain","panel","checkpoint","arm"]
    columns = ["fast_alignment","slow_alignment","fast_energy","slow_energy","cross_energy","gain"]
    f = components.groupby([*dimensions,"file"])[[*columns,"base"]].mean().groupby(level=dimensions).mean()
    relative = 100*f[columns].div(f.base,axis=0)
    relative.reset_index().to_csv(folder/"components.csv",index=False)
    e = edges.groupby([*dimensions,"crosses","file"])[["point","incumbent"]].mean()
    e = e.groupby(level=[*dimensions,"crosses"]).mean()
    e.assign(lag1_gain_pct=100*(1-e.point/e.incumbent)).reset_index().to_csv(folder/"edges.csv",index=False)


def figures(raw,base,folder):
    stage = raw.checkpoint.max()
    table = pd.concat([raw[raw.checkpoint.eq(stage)],base],ignore_index=True)
    dims = ["domain","panel","arm","lead"]
    data = table.groupby([*dims,"file"]).mse.mean().groupby(level=dims).mean()
    data.rename("mse").reset_index().to_csv(folder/"curves.csv",index=False)
    for (domain,panel),g in data.groupby(level=dims[:2]):
        w = g.droplevel(dims[:2]).unstack("arm")
        assert w.index.tolist()==list(range(1,21))
        legend = {name:label for name,label in DISPLAY.items() if name in w.columns}
        render(w,legend,folder/f"{domain}_{panel}_{stage}")
    for f in folder.glob("*.png"):
        with Image.open(f) as p:
            assert p.size==(1500,600)


def run(seeds,steps,out):
    out.mkdir(exist_ok=True,parents=True)
    a,b,components,edges,modes,identity = tables(seeds,steps)
    results = compare(a,b,modes,out)
    diagnostics(components,edges,out)
    figures(a,b,out)
    save(out,code=digest(Path(__file__)),fit=identity,seeds=seeds,steps=steps,
         new_native_denoises=0,new_confirmation_opened=0)
    keep = a.domain.unique()
    for key in keep:
        if key=="source":
            continue
        r = results.query('seed=="mean_seed" and checkpoint==@steps and domain==@key and metric=="mse"')
        refs = ["signed_selector","block_signed_parallel","strict_history","signed_parallel","motion_parallel","endpoint_whole"]
        print(r[r.reference.isin(refs)][["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    cli.add_argument("--steps",type=int,choices=(480,960,1440),default=480)
    cli.add_argument("--output",type=Path,default=HERE/"scores")
    a = cli.parse_args()
    run(a.seeds,a.steps,a.output)
