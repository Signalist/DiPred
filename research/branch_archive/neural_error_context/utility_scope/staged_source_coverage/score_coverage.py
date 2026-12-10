"""Score actual source-swap predictions by original trajectory and physical lead."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from audit_exact_originals import draws, interval
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_phase import pairs

from fit_coverage import ARMS, BASE, HERE, OUT as FIT, PREVIOUS, SEED

OUT=HERE/"score"
ORIG="original"
OLD_EVAL=HERE.parent/"staged_native_phase"/"opened_geometries"
OTHER=HERE.parent/"early_residual_transition"/"history_score"
METRICS=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr"]
KEY=["domain","panel","checkpoint","rate","arm","file"]
NATIVE_REFS=("native","simple_refit","strict_history","history_staged","empirical","fforma6","fforma12")


def physical_points(v):
    p=points(v)
    return p.groupby(KEY)[METRICS].mean().reset_index()


def archive(frame):
    fixed=[]
    for folder,file,selection in (
        (PREVIOUS/str(SEED),"causal_direct_physical.csv.gz",lambda x:x),
        (OLD_EVAL,"physical_leads.csv.gz",lambda x:x[x.arm.eq("causal_direct")&x.seed.eq(SEED)])
    ):
        trusted(folder,file)
        a=selection(pd.read_csv(folder/file,low_memory=False))
        fixed.append(a)
    prior=pd.concat(fixed,ignore_index=True)
    key=["domain","panel","checkpoint","rate","input_sha256","lead"]
    current=frame[frame.arm.eq(ORIG)]
    q=current.merge(prior,on=key,validate="one_to_one",suffixes=("","_archived"))
    assert len(q)==len(prior)
    omitted=current.merge(prior[key],on=key,how="left",indicator=True).query('_merge=="left_only"')
    assert omitted.checkpoint.eq(240).all()
    assert omitted.phase.eq("opened_replication").all()
    np.testing.assert_allclose(q.mse,q.mse_archived,rtol=4e-5,atol=2e-8)
    return float(np.max(abs(q.mse-q.mse_archived)))


def references():
    trusted(OTHER,"files.csv.gz")
    trusted(OLD_EVAL,"files.csv.gz")
    known=pd.read_csv(OTHER/"files.csv.gz",dtype={"seed":str}).query('seed=="42"')
    known=known[known.arm.isin(NATIVE_REFS)].assign(rate="pooled")
    old=pd.read_csv(OLD_EVAL/"files.csv.gz",dtype={"rate":str})
    old=old[old.arm.isin(NATIVE_REFS)].assign(checkpoint=480,panel=lambda a:a.domain,rate=lambda x:x.rate.replace({"all":"pooled"}))
    return pd.concat((known,old),ignore_index=True)[[*KEY,*METRICS]]


def all_files(raw):
    a=physical_points(raw).assign(rate=lambda p:p.rate.astype(str))
    r=a.assign(rate="pooled").groupby(KEY)[METRICS].mean().reset_index()
    d=pd.concat((r,a,references()),ignore_index=True)
    assert not d.duplicated(KEY).any()
    return d


def contrasts(files,output,arms):
    rng,exact,out=np.random.default_rng(656211),{},[]
    for (domain,panel,step,rate),p in files.groupby(KEY[:4]):
        b=p.set_index(["arm","file"])
        available=b.index.get_level_values("arm").unique()
        for arm in (*arms,ORIG):
            v=b.xs(arm,level="arm")
            for ref in (*arms,ORIG,BASE,*NATIVE_REFS):
                if ref==arm or ref not in available:
                    continue
                q=b.xs(ref,level="arm")
                assert v.index.equals(q.index),(domain,rate,arm,ref)
                if ref in (*arms,ORIG,BASE):
                    np.testing.assert_allclose(v["first"],q["first"],atol=1e-10,rtol=3e-6)
                for c in METRICS[:-1]:
                    effect=pairs(v,q,c,rng)
                    if effect and domain!="source" and rate=="pooled" and len(v)<=10:
                        n=len(v)
                        if n not in exact:
                            exact[n]=draws(n)
                        low,high=interval(v[c].to_numpy(),q[c].to_numpy(),*exact[n])
                        effect.update(group_lo=low,group_hi=high)
                    if effect:
                        out.append(dict(domain=domain,panel=panel,checkpoint=step,rate=rate,arm=arm,reference=ref,metric=c,**effect))
    result=pd.DataFrame(out)
    result.to_csv(output/"paired.csv",index=False)
    keep=result.query('checkpoint==480 and rate=="pooled" and arm=="new_domain" and reference in ["same_domain","early_axis_scalar"] and metric in ["mse","dynamic","lag1","late5"]')
    print(keep[["domain","panel","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


def action_terms(raw,output):
    keys=["domain","panel","arm","file","input_sha256","checkpoint"]
    stat=raw.groupby(keys)[["energy","dot","mse"]].mean().reset_index()
    projection=stat[stat.arm.eq(BASE)][[k for k in keys if k!="arm"]+["mse"]].rename(columns={"mse":"base_mse"})
    d=stat.merge(projection,on=[k for k in keys if k!="arm"],validate="many_to_one")
    np.testing.assert_allclose(d.mse,d.base_mse+d.energy-2*d["dot"],rtol=5e-6,atol=1e-8)
    d=d.assign(negative_alignment=d["dot"].lt(0),gain=d.base_mse-d.mse)
    files=d.groupby(["domain","panel","arm","checkpoint","file"])[["dot","energy","base_mse","negative_alignment","gain"]].mean()
    files.to_csv(output/"action_files.csv.gz",compression=GZIP)
    g=files.groupby(level=[0,1,2,3]).mean()
    g["twice_alignment_pct"]=200*g["dot"]/g.base_mse
    g["energy_pct"]=100*g.energy/g.base_mse
    g["gain_pct"]=100*g.gain/g.base_mse
    g.reset_index().to_csv(output/"action_summary.csv",index=False)


def curves(raw,output):
    trusted(OLD_EVAL,"curves.csv")
    trusted(OTHER,"curves.csv")
    d=raw.query("checkpoint==480")
    cols=["domain","panel","arm","lead"]
    q=d.groupby([*cols,"file","rate"]).mse.mean().groupby(level=[*cols,"file"]).mean().groupby(level=cols).mean()
    native_old=pd.read_csv(OLD_EVAL/"curves.csv",dtype={"rate":str}).query('arm=="native"')
    native_old=native_old.assign(panel=native_old.domain).groupby(cols).mse.mean()
    native_known=pd.read_csv(OTHER/"curves.csv").query('arm=="native"').groupby(cols).mse.mean()
    full=pd.concat((q,native_known,native_old)).rename("mse").reset_index()
    assert not full.duplicated(cols).any()
    full.to_csv(output/"curves.csv",index=False)
    names={ORIG:"Staged / original",BASE:"Learned first + scalar","native":"Native DiPred",
           ARMS[0]:"Equal-count old source","new_domain":"Equal-count new geometries"}
    if "new_domain_scaled" in d.arm.unique():
        names["new_domain_scaled"]="New source / normalized physical gradients"
    for (domain,panel),v in full.groupby(cols[:2]):
        a=v.pivot(index="lead",columns="arm",values="mse")
        assert a.index.to_list()==list(range(1,21))
        render(a,{k:n for k,n in names.items() if k in a},output/f"{domain}_{panel}")
    for file in output.glob("*.png"):
        assert Image.open(file).size==(1500,600)


def summarize(output,extension):
    output.mkdir(exist_ok=True)
    trusted(FIT,"physical_leads.csv.gz")
    raw=pd.read_csv(FIT/"physical_leads.csv.gz",low_memory=False)
    imp=archive(raw)
    if extension:
        trusted(extension,"physical_leads.csv.gz")
        data=pd.read_csv(extension/"physical_leads.csv.gz",low_memory=False)
        raw=pd.concat((raw,data),ignore_index=True)
    arms=(*ARMS,"new_domain_scaled") if extension else ARMS
    files=all_files(raw)
    files.to_csv(output/"files.csv.gz",index=False,compression=GZIP)
    files.groupby(KEY[:-1])[METRICS].mean().reset_index().to_csv(output/"absolute.csv",index=False)
    contrasts(files,output,arms)
    action_terms(raw,output)
    curves(raw,output)
    save(output,code=digest(Path(__file__)),fit=digest(FIT/"receipt.json"),
         extension=digest(extension/"receipt.json") if extension else None,
         max_archived_mse_difference=imp,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--extension",type=Path)
    a=p.parse_args()
    summarize(a.output,a.extension)
