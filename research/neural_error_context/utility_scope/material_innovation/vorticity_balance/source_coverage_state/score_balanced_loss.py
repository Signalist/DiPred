"""Compare fixed per-geometry supervision weights with unweighted physical MSE."""
import pandas as pd

from acquire_poitiers import sha_file,write
from fit_balanced_loss import OUT as FIT
from prepare_coverage import ROOT
from score_isolated_first import build,raw
from score_coverage import compare
from score_external import METRICS

OUT=ROOT/"balanced_score"
PAIRS=[("logit_balanced",r) for r in ("parallel","ordinary_logit","prior_final","fixed_H","simple_refit")]
PAIRS += [("prior_balanced",r) for r in ("prior_isolated","prior_final","fixed_H","simple_refit")]


def main():
    OUT.mkdir(exist_ok=True)
    z,refs,_=build()
    q=raw(FIT)
    q["label"]=q.anchor.map({"ordinary_logit":"logit_balanced","prior_final":"prior_balanced"})
    assert q.label.notna().all()
    data=pd.concat([q,z[z.seed.eq(42)],refs],ignore_index=True)
    sub=data[data.has_physical_dt & ((data.rate.eq(1)&data.lead.mod(2).eq(0))|(data.rate.eq(2)&data.lead.le(10)))].copy()
    sub["physical_lead"]=sub.lead.where(sub.rate.eq(2),sub.lead//2)
    assert sub.groupby(["domain","file","boundary","label","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    out=[]
    for view,frame,m in (("complete",data,METRICS),("common",sub,("mse",))):
        for s,g in frame.assign(clock=frame.rate).groupby("checkpoint"):
            for a,b in PAIRS:
                for k in m:
                    out.extend(dict(view=view,checkpoint=s,metric=k,arm=a,reference=b,**r) for r in compare(g,k,a,b))
    t=pd.DataFrame(out)
    t.to_csv(OUT/"paired.csv",index=False)
    all_keys=["domain","rate","checkpoint","label","file"]
    by_file=data.groupby(all_keys)[[*METRICS,"fluctuation","fluct_corr"]].mean()
    by_file.groupby(level=all_keys[:-1]).mean().to_csv(OUT/"domain_absolute.csv")
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),paired_rows=len(t),new_native_denoises=0,
          products={a.name:sha_file(a) for a in OUT.glob("*.csv")}))
    print(t.query("checkpoint==640 & view=='complete' & metric=='mse' & rate==0")[[
          "domain","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
