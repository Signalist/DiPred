"""Pair supervised file-dose fits against the original cold and wide controls."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_balanced_replication import SEEDS
from fit_cold_source_dose import OUT as FIT,ROOT,TARGET
from score_cold_geometry import paired_frame
from score_coverage import compare
from score_external import METRICS
from score_isolated_first import OBSERVATION,raw

OUT=ROOT/"cold_source_dose_score"
REF=("without_cylinder/plain","prior_plain","prior_balanced","prior_final","history_balanced")
PAIRS=[(a,b) for a in ("dose_1","dose_4") for b in REF]+[("dose_4","dose_1")]
LABELS={"native":"Native DiPred","prior_final":"Frozen strong point","without_cylinder/plain":"Zero source files",
        "dose_1":"One source file","dose_4":"Four source files","prior_plain":"All 48 source files","prior_balanced":"All 48 + balanced"}


def compare_dose(q):
    ans=[]
    c=q[((q.rate.eq(1)&q.lead.mod(2).eq(0)) | (q.rate.eq(2)&q.lead.le(10)))].copy()
    c["common_time"]=c.lead.where(c.rate.eq(2),c.lead//2)
    assert c.groupby(["file","boundary","label","checkpoint","common_time"]).rate.nunique().eq(2).all()
    for view,subset,k in (("complete",q,METRICS),("common",c,("mse",))):
        for t,s in subset.assign(clock=subset.rate).groupby("checkpoint"):
            for m in k:
                for a,b in PAIRS:
                    ans.extend(dict(view=view,checkpoint=t,metric=m,arm=a,reference=b,**r)
                               for r in compare(s,m,a,b) if r["domain"]!="macro")
    return ans


def main():
    OUT.mkdir(exist_ok=True)
    held,refs,_=paired_frame()
    h=held[held.domain.eq(TARGET)&held.label.isin(REF)]
    r=refs[refs.domain.eq(TARGET)&refs.label.isin(("native","prior_final"))]
    x=raw(FIT).assign(label=lambda q:q.arm)
    q=pd.concat([x,h],ignore_index=True)
    groups=q.groupby(OBSERVATION)
    assert groups.seed.nunique().eq(3).all()
    average=groups[list(METRICS)].mean().reset_index()
    records=[]
    for seed in SEEDS:
        records.extend(dict(seed=str(seed),**v) for v in compare_dose(pd.concat([q[q.seed.eq(seed)],r],ignore_index=True)))
    combined=pd.concat([average,r],ignore_index=True)
    records.extend(dict(seed="three_seed",**v) for v in compare_dose(combined))
    scores=pd.DataFrame(records)
    scores.to_csv(OUT/"paired.csv",index=False)
    data=[]
    for rate,point in combined[combined.checkpoint.eq(640)&combined.label.isin(LABELS)].groupby("rate"):
        f=point.groupby(["file","lead","label"]).mse.mean().groupby(level=[1,2]).mean().unstack()
        assert f.index.tolist()==list(range(1,21)) and set(f)==set(LABELS)
        render(f,LABELS,OUT/f"rate{rate}")
        data.append(f.assign(rate=rate).reset_index())
    pd.concat(data,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    figures=list(OUT.glob("*.png"))
    assert len(figures)==4 and all(Image.open(f).size==(1500,600) for f in figures)
    a=pd.read_csv(FIT/"utility.csv.gz")
    cols=["baseline","mse","dot","energy"]
    u=a.groupby(["dose","step","rate","seed","file"])[cols].mean().groupby(level=[0,1,2]).mean()
    u.assign(actual_pct=100*(1-u.mse/u.baseline),twice_alignment_pct=200*u["dot"]/u.baseline,energy_pct=100*u.energy/u.baseline).to_csv(OUT/"utility.csv")
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(scores.query("seed=='three_seed' & checkpoint==640 & metric=='mse' & rate==0")[[
          "view","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
