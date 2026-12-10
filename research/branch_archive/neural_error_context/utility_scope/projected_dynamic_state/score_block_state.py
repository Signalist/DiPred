"""Evaluate per-original physical risk and projected update utility."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from block_data import HERE
from fit_block_state import OUT, SEEDS
from fit_members import STAGES
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from replay_relative_endpoints import OUT as RELATIVE
from score_phase import pairs
from state_head import ARMS

KEY = ["phase","domain","panel","role","file","member","origin","rate","stratum","input_sha256"]
METRICS = ("mse","mean_field","dynamic","first","early5","late5","lag1","lag4")
BASE = ("native","simple_refit","strict_history","strong_direct","prior_odd","prior_final","constant_blend",
        "projected_temporal_smooth","history_endpoint","native_endpoint","fforma6","empirical","past_mean","persistence",
        "signed_selector","motion_selector")
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","strict_history":"Strict history",
           "prior_odd":"Prior odd response","constant_blend":"Frozen constant blend","signed_selector":"Signed selector",
           "signed_recurrent":"Projected signed recurrence","signed_parallel":"Projected signed parallel",
           "motion_recurrent":"Projected motion recurrence","history_query_recurrent":"History query recurrence"}


def selector(earlier,refs):
    sample = refs[refs.arm.eq("native")][[*KEY,"lead","checkpoint","seed"]]
    labels = ("mse","dynamic","mean_field")
    result = []
    for name in ("signed","motion"):
        cols = ["input_sha256","lead",*labels]
        current = earlier[earlier.seed.eq(42)&earlier.arm.eq(name)][cols]
        merged = sample.merge(current,on=["input_sha256","lead"],validate="one_to_one")
        assert len(merged)==len(sample)
        form = {k:np.nan for k in ("lag1","lag4","fluctuation","fluct_corr","target_fluctuation")}
        result.append(merged.assign(arm=name+"_selector",**form))
    return pd.concat(result,ignore_index=True)


def read(seeds):
    trust = trusted(RELATIVE,"physical_leads.csv.gz")
    stored = pd.read_csv(RELATIVE/"physical_leads.csv.gz",low_memory=False)
    raw,refs,identities = [],[],{}
    common = [k for k in ARMS if all((OUT/str(seed)/f"{k}_physical_leads.csv.gz").is_file() for seed in seeds)]
    assert common
    for seed in seeds:
        out = OUT/str(seed)
        trusted(out,"references.csv.gz")
        ref = pd.read_csv(out/"references.csv.gz",low_memory=False)
        extras = selector(stored,ref)
        refs.append(pd.concat((ref,extras),ignore_index=True))
        for arm in common:
            f = out/f"{arm}_physical_leads.csv.gz"
            if f.exists():
                trusted(out,f.name)
                raw.append(pd.read_csv(f,low_memory=False))
        identities[seed] = digest(out/"receipt.json")
    raw,refs = pd.concat(raw,ignore_index=True),pd.concat(refs,ignore_index=True)
    for data in (raw,refs):
        sizes = data.groupby([*KEY,"seed","checkpoint","arm"],dropna=False).lead.agg(["min","max","size","nunique"])
        assert sizes.eq({"min":1,"max":20,"size":20,"nunique":20}).all().all()
    assert raw.groupby([*KEY,"checkpoint","arm"],dropna=False).seed.nunique().eq(len(seeds)).all()
    return raw,refs,dict(fits=identities,selector=trust["products"]["physical_leads.csv.gz"])


def stats(raw,base,out,arms=tuple(ARMS)):
    base = points(base)
    all_windows = pd.concat([points(raw),*[base.assign(checkpoint=j) for j in STAGES]],ignore_index=True)
    all_windows.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    variants = pd.concat((all_windows.assign(seed=all_windows.seed.astype(str)),all_windows.assign(seed="mean_seed")),ignore_index=True)
    cols = [*METRICS,"fluctuation","fluct_corr"]
    levels = ["domain","panel","checkpoint","seed"]
    f = variants.groupby([*levels,"arm","file"])[cols].mean()
    f.reset_index().to_csv(out/"files.csv.gz",index=False,compression=GZIP)
    f.groupby(level=[*levels,"arm"]).mean().reset_index().to_csv(out/"absolute.csv",index=False)
    rng = np.random.default_rng(492087)
    report = []
    for keys,g in f.groupby(level=levels):
        table = g.droplevel(levels)
        methods = set(table.index.get_level_values("arm"))
        for arm in arms:
            if arm not in methods:
                continue
            a = table.xs(arm,level="arm")
            for ref in (*BASE,*arms):
                if ref==arm or ref not in methods:
                    continue
                b = table.xs(ref,level="arm")
                assert a.index.equals(b.index)
                for metric in METRICS:
                    if b[metric].isna().all():
                        continue
                    assert a[metric].notna().all() and b[metric].notna().all()
                    if (comp:=pairs(a,b,metric,rng)):
                        report.append(dict(zip(levels,keys),arm=arm,reference=ref,metric=metric,**comp))
    result = pd.DataFrame(report)
    result.to_csv(out/"paired.csv",index=False)
    return result


def actions(raw,base,out):
    cols = [*KEY,"seed"]
    anchor = base[base.arm.eq("constant_blend")].groupby(cols,dropna=False).mse.mean()
    by = ["domain","panel","checkpoint","arm"]
    score = raw.groupby([*cols,"arm","checkpoint"],dropna=False)[["mse","dot","energy","mean_field","dynamic"]].mean().reset_index()
    score["anchor"] = anchor.loc[score.set_index(cols).index].to_numpy()
    score["gain"] = score.anchor-score.mse
    score["twice_alignment"] = 2*score["dot"]
    np.testing.assert_allclose(score.gain,score.twice_alignment-score.energy,rtol=4e-3,atol=5e-8)
    score.to_csv(out/"action_windows.csv.gz",index=False,compression=GZIP)
    f = score.groupby([*by,"file"])[["anchor","gain","twice_alignment","energy"]].mean().groupby(level=by).mean()
    z = 100*f.drop(columns="anchor").div(f.anchor,axis=0)
    z.reset_index().to_csv(out/"action_summary.csv",index=False)


def figures(raw,refs,out,display=DISPLAY):
    v = pd.concat((raw[raw.checkpoint.eq(STAGES[-1])],refs),ignore_index=True)
    names = ["domain","panel","arm","lead"]
    p = v.groupby([*names,"file"]).mse.mean().groupby(level=names).mean()
    p.rename("mse").reset_index().to_csv(out/"curves.csv",index=False)
    for (domain,panel),t in p.groupby(level=names[:2]):
        w = t.droplevel(names[:2]).unstack("arm")
        assert w.index.tolist()==list(range(1,21))
        legend = {arm:text for arm,text in display.items() if arm in w.columns}
        render(w,legend,out/f"{domain}_{panel}_480")
    for f in out.glob("*.png"):
        with Image.open(f) as im:
            assert im.size==(1500,600)


def run(seeds,out):
    out.mkdir(parents=True,exist_ok=True)
    raw,base,identity = read(seeds)
    result = stats(raw,base,out)
    actions(raw,base,out)
    figures(raw,base,out)
    save(out,code=digest(Path(__file__)),data=identity,seeds=seeds,new_native_denoises=0,new_confirmation_opened=0)
    clip = result.query('seed=="mean_seed" and metric=="mse" and checkpoint==480 and domain!="source"')
    print(clip[clip.reference.isin(("constant_blend","signed_selector","strict_history","signed_parallel","motion_recurrent"))][
        ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    cli.add_argument("--output",type=Path,default=HERE/"score")
    args = cli.parse_args()
    run(args.seeds,args.output)
