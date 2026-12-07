"""Score target-geometry omissions and matched omissions of a different geometry."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_balanced_replication import SEEDS
from fit_cold_geometry import GEOMETRIES,LOSSES,OUT as FIT,ROOT
from run_innovations import read_json
from score_coverage import compare
from score_balanced_replication import panels
from score_external import METRICS
from score_isolated_first import OBSERVATION,raw

OUT=ROOT/"cold_geometry_score"


def arm(geo,loss):
    return f"without_{geo[len('numerical_'):]}/{loss}"


def paired_frame():
    trial=raw(FIT).assign(label=lambda q:q.arm)
    wide,refs,_=panels()
    keep=["prior_plain","prior_balanced","history_balanced","prior_history_query"]
    all_inputs=pd.concat([trial,wide[wide.label.isin(keep)]],ignore_index=True)
    base=refs[refs.label.isin(["prior_final","fixed_H","native","simple_refit","ordinary_logit","ordinary_ridge"])].copy()
    chosen=all_inputs[all_inputs.domain.isin(GEOMETRIES)]
    check=chosen.groupby(OBSERVATION).seed.nunique()
    assert not chosen.duplicated([*OBSERVATION,"seed"]).any() and check.eq(3).all()
    extra=["actual_dt_s","has_physical_dt"]
    avg=chosen.groupby(OBSERVATION,as_index=False)[list(METRICS)].mean()
    avg=avg.merge(chosen[chosen.seed.eq(42)][[*OBSERVATION,*extra]],on=OBSERVATION,validate="one_to_one")
    return chosen,base[base.domain.isin(GEOMETRIES)],avg


def contrasts(geo):
    pairs=[(arm(geo,a),f"prior_{a}") for a in LOSSES]
    pairs += [(arm(geo,a),arm(r,a)) for r in GEOMETRIES if r!=geo for a in LOSSES]
    pairs += [(arm(geo,"balanced"),r) for r in (arm(geo,"plain"),"prior_final","simple_refit","ordinary_logit",
                "ordinary_ridge","native","fixed_H","history_balanced")]
    return pairs


def paired(q):
    result=[]
    common=q[((q.rate.eq(1)&q.lead.mod(2).eq(0))|(q.rate.eq(2)&q.lead.le(10)))].copy()
    common["time_index"]=common.lead.where(common.rate.eq(2),common.lead//2)
    assert common.groupby(["domain","file","boundary","label","checkpoint","time_index"]).rate.nunique().eq(2).all()
    for view,candidate,metrics in (("complete",q,METRICS),("common",common,("mse",))):
        grouping=["checkpoint","domain","rate","file","label"]
        f=candidate.groupby(grouping,as_index=False)[list(metrics)].mean()
        for (s,g),t in f.assign(clock=f.rate).groupby(["checkpoint","domain"]):
            for a,b in contrasts(g):
                for k in metrics:
                    # Restrict to the one target geometry. Compare emits its two strata and one within-target aggregate.
                    comparisons=compare(t,k,a,b)
                    result.extend(dict(view=view,checkpoint=s,target=g,metric=k,arm=a,reference=b,**x)
                                  for x in comparisons if x["domain"]!="macro")
    return result


def signed_utility():
    f=FIT/"utility.csv.gz"
    assert sha_file(f)==read_json(FIT/"receipt.json")["products"][f.name]
    q=pd.read_csv(f)
    choose=q.domain.isin(GEOMETRIES)
    assert ((q.baseline-q.mse-2*q["dot"]+q.energy).abs()<1e-7).all()
    cols=["baseline","mse","dot","energy"]
    keys=["excluded_geometry","objective","domain","step","rate"]
    file=q[choose].groupby([*keys,"file","seed"])[cols].mean()
    avg=file.groupby(level=keys).mean()
    avg.assign(result_pct=100*(1-avg.mse/avg.baseline),twice_alignment_pct=200*avg["dot"]/avg.baseline,
               energy_pct=100*avg.energy/avg.baseline).to_csv(OUT/"signed_utility.csv")


def plots(q,r):
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    data=[]
    for (g,k),a in pd.concat([q,r],ignore_index=True).query("checkpoint==640").groupby(["domain","rate"]):
        labels={"native":"Native DiPred","simple_refit":"SimpleRes","prior_final":"Frozen strong point",
                "prior_balanced":"Wide-source balanced",arm(g,"plain"):"Without target geometry + plain",
                arm(g,"balanced"):"Without target geometry + balanced"}
        s=a[a.label.isin(labels)].groupby(["file","lead","label"]).mse.mean().groupby(level=[1,2]).mean().unstack()
        assert s.index.tolist()==list(range(1,21)) and set(s)==set(labels)
        render(s,labels,dest/f"{g}_rate{k}")
        data.append(s.assign(domain=g,rate=k).reset_index())
    pd.concat(data,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    assert len(list(dest.glob("*.png")))==12 and all(Image.open(f).size==(1500,600) for f in dest.glob("*.png"))


def main():
    OUT.mkdir(exist_ok=True)
    q,r,avg=paired_frame()
    rows=[]
    for seed in SEEDS:
        group=q[q.seed.eq(seed)]
        rows.extend(dict(seed=str(seed),**x) for x in paired(pd.concat([group,r],ignore_index=True)))
    rows.extend(dict(seed="three_seed",**x) for x in paired(pd.concat([avg,r],ignore_index=True)))
    score=pd.DataFrame(rows)
    score.to_csv(OUT/"paired.csv",index=False)
    d=pd.concat([q,r],ignore_index=True).groupby(["domain","rate","checkpoint","seed","label","file"])[list(METRICS)].mean()
    d.to_csv(OUT/"file_scores.csv")
    d.groupby(level=[0,1,2,3,4]).mean().to_csv(OUT/"domain_absolute.csv")
    signed_utility()
    plots(avg,r)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),model=sha_file(FIT/"receipt.json"),new_native_denoises=0,
          paired_rows=len(score),products={str(f.relative_to(OUT)):sha_file(f) for f in OUT.rglob("*") if f.is_file() and f.name!="receipt.json"}))
    chosen=score.query("view=='complete' & checkpoint==640 & metric=='mse' & rate==0 & seed=='three_seed'")
    print(chosen[["domain","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
