"""Pair the transported-first full-horizon candidates on the same physical originals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from causal_transport import ARMS as CAUSAL,OUT as CAUSAL_OUT
from fit_block_state import OUT as BASE
from fit_continuous import HERE,OUT as CONT
from fit_phase import GZIP,points,save,trusted
from fit_transport_state import ARMS as JOINT,OUT as JOINT_OUT
from kinematics_data import digest
from prepare_initial_field import OUT as SCALAR
from score_phase import pairs

OUT = HERE/"transport_score"
METRICS = ("mse","first","early5","late5","dynamic","lag1","lag4","mean_field","fluctuation")
DISPLAY = {"native":"Native DiPred","strict_history":"Strict history","signed_selector":"Frozen selector",
           "early_axis_scalar":"Source-fit first-field transfer","continuous_parallel":"Continuous parallel",
           "transport_direct":"Joint direct first-field features","transport_initial":"Joint learned initial field",
           "causal_direct":"Independent first issue + direct continuation","causal_recurrent":"Independent first issue + recurrence", "simple_refit":"SimpleRes",
           "strong_direct":"Strong direct"}


def run(seeds,pilot,output):
    output.mkdir(exist_ok=True)
    actual,edge,identity = [],[],{}
    extra = ((JOINT_OUT,JOINT),) if pilot else ()
    for r,names in ((CAUSAL_OUT,CAUSAL),*extra):
        for seed in seeds:
            d = r/str(seed)
            identity[f"{r.relative_to(HERE)}/{seed}"] = digest(d/"receipt.json")
            for name in names:
                f = f"{name}_physical.csv.gz"
                q = f"{name}_edges.csv.gz"
                for s in (f,q):
                    trusted(d,s)
                actual.append(pd.read_csv(d/f,low_memory=False))
                edge.append(pd.read_csv(d/q,low_memory=False))
    stage = CAUSAL+JOINT if pilot else CAUSAL
    a = pd.concat(actual,ignore_index=True)
    prior,constant = BASE/"42",SCALAR
    trusted(prior,"references.csv.gz")
    trusted(constant,"physical_leads.csv.gz")
    fixed = pd.read_csv(prior/"references.csv.gz",low_memory=False)
    baseline = pd.read_csv(constant/"physical_leads.csv.gz",low_memory=False)
    references = pd.concat((fixed[~fixed.arm.isin(baseline.arm.unique())],baseline),ignore_index=True)
    refs, continuous = [], {}
    for seed in seeds:
        folder = CONT/str(seed)
        item = "signed_parallel_physical.csv.gz"
        trusted(folder,item)
        continuous[seed] = digest(folder/"receipt.json")
        fitted = pd.read_csv(folder/item,low_memory=False).query('checkpoint==480').assign(arm="continuous_parallel")
        frame = pd.concat((references,fitted),ignore_index=True).assign(seed=seed)
        assert not frame.duplicated(["input_sha256","lead","arm"]).any()
        refs.append(frame)
    refs = pd.concat(refs,ignore_index=True)
    groups = ["domain","panel","checkpoint","seed"]
    full = pd.concat((points(a),*[points(refs.assign(checkpoint=h)) for h in sorted(a.checkpoint.unique())]),ignore_index=True)
    v = pd.concat((full.assign(seed=full.seed.astype(str)),full.assign(seed="mean_seed")),ignore_index=True)
    f = v.groupby([*groups,"arm","file"])[list(METRICS)+["fluct_corr"]].mean()
    f.reset_index().to_csv(output/"files.csv.gz",index=False,compression=GZIP)
    f.groupby(level=[*groups,"arm"]).mean().reset_index().to_csv(output/"absolute.csv",index=False)
    results = []
    rng = np.random.default_rng(206004)
    for keys,v in f.groupby(level=groups):
        by = v.droplevel(groups)
        for mode in stage:
            for ref in by.index.get_level_values("arm").unique():
                if mode==ref:
                    continue
                first,second = (by.xs(s,level="arm") for s in (mode,ref))
                assert first.index.equals(second.index)
                for metric in METRICS:
                    q = pairs(first,second,metric,rng)
                    if q:
                        results.append(dict(zip(groups,keys),arm=mode,reference=ref,metric=metric,**q))
    report = pd.DataFrame(results)
    report.to_csv(output/"paired.csv",index=False)
    edges = pd.concat(edge,ignore_index=True)
    groups = ["domain","panel","arm","checkpoint","lead"]
    physical = edges.groupby([*groups,"file"])[["point","incumbent"]].mean().groupby(level=groups).mean()
    physical.assign(gain_pct=100*(1-physical.point/physical.incumbent)).reset_index().to_csv(output/"edges.csv",index=False)
    table = pd.concat((a[a.checkpoint.eq(480)],refs),ignore_index=True)
    d = ["domain","panel","arm","lead"]
    curve = table.groupby([*d,"file"]).mse.mean().groupby(level=d).mean()
    curve.rename("mse").reset_index().to_csv(output/"curves.csv",index=False)
    for (domain,panel),z in curve.groupby(level=["domain","panel"]):
        v = z.droplevel(["domain","panel"]).unstack("arm")
        assert v.index.tolist()==list(range(1,21))
        render(v,{k:x for k,x in DISPLAY.items() if k in v},output/f"{domain}_{panel}")
    for file in output.glob("*.png"):
        with Image.open(file) as img:
            assert img.size==(1500,600)
    save(output,code=digest(Path(__file__)),fit=identity,source_scalar=digest(constant/"receipt.json"),
         baseline=digest(prior/"receipt.json"),continuous=continuous,seeds=seeds,
         new_native_denoises=0,new_confirmation_opened=0)
    v = report.query('seed=="mean_seed" and checkpoint==480 and domain!="source" and metric in ("mse","first","late5","lag1") and reference in ("early_axis_scalar","causal_direct","strict_history")')
    print(v[["domain","panel","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--output",type=Path,default=OUT)
    a = cli.parse_args()
    run([42] if a.pilot else [42,7,109],a.pilot,a.output)
