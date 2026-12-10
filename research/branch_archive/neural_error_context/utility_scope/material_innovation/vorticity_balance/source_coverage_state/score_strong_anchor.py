"""Score the strong-anchor factorial on the existing paired original-file panel."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_coverage import OUT as FIRST,STEPS
from fit_strong_anchor import ANCHOR,OUT as FIT
from prepare_coverage import ROOT
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS

OUT=ROOT/"strong_score"
CURVES={"native":"Native DiPred","simple_refit":"SimpleRes","strong_direct":"Published direct",
        ANCHOR:"Frozen logit combination","prior_final":"Previous final","fixed_H":"Frozen history",
        "broad/k4":"Broad recurrent","broad/parallel":"Broad parallel","narrow/k4":"Narrow recurrent"}
KEYS=["domain","file","origin","rate","member","checkpoint","lead","label"]
SCORES=[*METRICS,"fluctuation","fluct_corr"]


def verified(root):
    p=root/"physical_leads.csv.gz"
    assert read_json(root/"receipt.json")["products"][p.name]==sha_file(p)
    q=pd.read_csv(p)
    q["label"]=q.arm.where(q.scope.eq("reference"),q.scope+"/"+q.arm)
    assert not q.duplicated(KEYS).any()
    return q


def main():
    OUT.mkdir(exist_ok=True)
    plots=OUT/"figures"
    plots.mkdir(exist_ok=True)
    q=verified(FIT)
    previous=verified(FIRST)
    common_references=sorted(set(q.loc[q.scope.eq("reference"),"label"])&set(previous.label))
    current=q[q.label.isin(common_references)].set_index(KEYS).sort_index()[SCORES]
    aligned=previous[previous.label.isin(common_references)].set_index(KEYS).sort_index()[SCORES]
    assert current.equals(aligned)
    all_pairs=[(f"{s}/{a}",ANCHOR) for s in ("narrow","broad") for a in ("k4","parallel")]
    all_pairs += [(f"{s}/k4",f"{s}/parallel") for s in ("narrow","broad")]
    all_pairs += [(f"broad/{a}",f"narrow/{a}") for a in ("k4","parallel")]
    all_pairs += [("broad/k4",it) for it in ("native","simple_refit","strong_direct","prior_final","fixed_H",
                                               "ordinary_ridge","empirical","fforma6")]
    grid=q[q.has_physical_dt & ((q.rate.eq(1)&q.lead.mod(2).eq(0))|(q.rate.eq(2)&q.lead.le(10)))].copy()
    grid["physical_lead"]=grid.lead.where(grid.rate.eq(2),grid.lead//2)
    assert grid.groupby(["domain","file","boundary","label","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    rows=[]
    for view,part,metrics in (("complete",q,METRICS),("common",grid,("mse",))):
        for step,data in part.assign(clock=part.rate).groupby("checkpoint"):
            for metric in metrics:
                for a,b in all_pairs:
                    rows.extend(dict(scope=view,checkpoint=step,metric=metric,arm=a,reference=b,**r)
                                for r in compare(data,metric,a,b))
    p=pd.DataFrame(rows)
    p.to_csv(OUT/"paired.csv",index=False)
    by_file=q.groupby(["domain","rate","checkpoint","label","file"])[SCORES].mean()
    by_file.to_csv(OUT/"file_scores.csv")
    by_file.groupby(level=[0,1,2,3]).mean().to_csv(OUT/"domain_absolute.csv")
    u=FIT/"utility.csv.gz"
    assert read_json(FIT/"receipt.json")["products"][u.name]==sha_file(u)
    indices=["scope","arm","step","domain","rate"]
    v=pd.read_csv(u).groupby([*indices,"file"])[["baseline","mse","dot","energy"]].mean().groupby(level=indices).mean()
    assert ((v.baseline-v.mse-2*v["dot"]+v.energy).abs()<1e-8).all()
    v.assign(result_pct=100*(1-v.mse/v.baseline),twice_alignment_pct=200*v["dot"]/v.baseline,
             energy_pct=100*v.energy/v.baseline).to_csv(OUT/"signed_utility.csv")
    data=[]
    for (domain,rate),s in q[q.checkpoint.eq(STEPS[-1])&q.label.isin(CURVES)].groupby(["domain","rate"]):
        a=s.groupby(["file","label","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
        assert a.index.tolist()==list(range(1,21)) and set(a)==set(CURVES)
        render(a,CURVES,plots/f"{domain}_rate{rate}")
        data.append(a.assign(domain=domain,rate=rate).reset_index())
    pd.concat(data,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    imgs=list(plots.glob("*.png"))
    assert len(imgs)==18 and all(Image.open(a).size==(1500,600) for a in imgs)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),first_fit=sha_file(FIRST/"receipt.json"),
          common_reference_rows=len(current),lead_rows=len(q),paired_rows=len(p),new_native_denoises=0,
          products={str(a.relative_to(OUT)):sha_file(a) for a in OUT.rglob("*") if a.is_file() and a.name!="receipt.json"}))
    print(p.query("domain=='macro' & scope=='complete' & metric=='mse'")[[
        "checkpoint","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
