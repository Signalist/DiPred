"""Evaluate frozen observed-error heads on the actual matched observation and target files."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_balanced_replication import OUT as REPLICATED
from fit_cold_geometry import OUT as COLD
from fit_observed_transition import COLD_TARGET,OUT as FIT,ROOT
from score_balanced_replication import panels
from score_coverage import compare
from score_external import METRICS
from score_isolated_first import OBSERVATION,raw
from run_innovations import read_json
from transition_model import ARMS

OUT=ROOT/"score"
STRONG=("native","simple_refit","strong_direct","prior_final","fixed_H","empirical","fforma6","ordinary_logit","ordinary_ridge",
        "history_balanced","prior_balanced","prior_plain","cold_retained")
PAIRS=[(f"{v}/signed",f"{v}/{a}") for v in ("cold","wide") for a in ARMS if a!="signed"]
PAIRS += [(f"{v}/signed",r) for v in ("cold","wide") for r in STRONG]
PAIRS += [("cold/signed","wide/signed"),("cold/parallel","wide/parallel"),("cold/parallel","cold/raw"),
          ("cold/parallel","prior_final"),("wide/parallel","prior_final")]
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","prior_final":"Frozen strong point",
        "history_balanced":"Strict history","cold/signed":"Cold paired signed transition",
        "cold/shuffled":"Cold signed mismatched", "cold/raw":"Cold raw observed ",
        "cold/no_hindcast":"Cold history only", "cold/parallel":"Cold paired parallel",
        "wide/signed":"Wide paired signed transition"}


def combine():
    q=raw(FIT)
    q["label"]=q.scope+"/"+q.arm
    old,refs,_=panels()
    old=old[old.seed.eq(42)&old.label.isin(STRONG)]
    c=raw(COLD).query("seed==42 & arm=='without_cylinder/balanced'").assign(label="cold_retained")
    all_=pd.concat([q,refs,old,c],ignore_index=True)
    assert not all_.duplicated(OBSERVATION).any()
    assert all_.groupby("label").size().nunique()==1
    return all_


def paired(raw):
    grids=raw[raw.has_physical_dt & ((raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10)))].copy()
    grids["common_lead"]=grids.lead.where(grids.rate.eq(2),grids.lead//2)
    assert grids.groupby(["domain","file","boundary","label","checkpoint","common_lead"]).rate.nunique().eq(2).all()
    out=[]
    for view,data,metrics in (("complete",raw,METRICS),("common",grids,("mse",))):
        d=data.groupby(["checkpoint","domain","rate","file","label"],as_index=False)[list(metrics)].mean()
        for step,q in d.assign(clock=d.rate).groupby("checkpoint"):
            for m in metrics:
                for a,b in PAIRS:
                    out.extend(dict(view=view,checkpoint=step,metric=m,arm=a,reference=b,**r) for r in compare(q,m,a,b))
    return pd.DataFrame(out)


def utility():
    f=FIT/"utility.csv.gz"
    assert read_json(FIT/"receipt.json")["products"][f.name]==sha_file(f)
    x=pd.read_csv(f)
    assert ((x.baseline-x.mse-2*x["dot"]+x.energy).abs()<1e-7).all()
    keys=["scope","arm","checkpoint","domain","rate"]
    u=x.groupby([*keys,"file"])[["baseline","mse","dot","energy"]].mean().groupby(level=keys).mean()
    u.assign(mse_reduction_pct=100*(1-u.mse/u.baseline),twice_alignment_pct=200*u["dot"]/u.baseline,
             energy_pct=100*u.energy/u.baseline).to_csv(OUT/"utility.csv")


def plots(q):
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    data=[]
    for (g,c),x in q[q.checkpoint.eq(640)&q.label.isin(LABELS)].groupby(["domain","rate"]):
        a=x.groupby(["file","lead","label"]).mse.mean().groupby(level=[1,2]).mean().unstack("label")
        assert a.index.tolist()==list(range(1,21)) and set(a)==set(LABELS)
        render(a,LABELS,folder/f"{g}_rate{c}")
        data.append(a.assign(domain=g,rate=c).reset_index())
    pd.concat(data,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    imgs=list(folder.glob("*.png"))
    assert len(imgs)==18 and all(Image.open(p).size==(1500,600) for p in imgs)


def main():
    OUT.mkdir(exist_ok=True)
    q=combine()
    score=paired(q)
    score.to_csv(OUT/"paired.csv",index=False)
    reductions=[*METRICS,"fluctuation","fluct_corr"]
    result=q.groupby(["domain","rate","checkpoint","label","file"])[reductions].mean()
    result.to_csv(OUT/"file_scores.csv")
    result.groupby(level=[0,1,2,3]).mean().to_csv(OUT/"domain_absolute.csv")
    utility()
    plots(q)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),data=sha_file(FIT/"receipt.json"),
          cold_ref=sha_file(COLD/"receipt.json"),wide_ref=sha_file(REPLICATED/"receipt.json"),new_native_denoises=0,
          products={str(p.relative_to(OUT)):sha_file(p) for p in OUT.rglob("*") if p.is_file() and p.name!="receipt.json"}))
    print(score.query("checkpoint==640 & metric=='mse' & rate==0 & domain in [@COLD_TARGET,'macro'] & view=='complete'")[[
        "domain","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
