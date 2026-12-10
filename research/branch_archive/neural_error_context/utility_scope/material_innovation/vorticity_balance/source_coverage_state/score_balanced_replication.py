"""Score all seeds and matched Native ablations by paired original file."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_balanced_loss import OUT as FIRST
from fit_balanced_replication import CONFIGS,OUT as FIT,ROOT,SEEDS
from fit_isolated_first import OUT as ISOLATED
from fit_strong_anchor import OUT as STRONG
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_isolated_first import OBSERVATION,raw

OUT=ROOT/"replication_score"
REFERENCES=("native","simple_refit","strong_direct","ordinary_logit","ordinary_ridge","fixed_H","prior_final","empirical","fforma6")
METRICS_ALL=(*METRICS,"fluctuation","fluct_corr")
PAIRS=[("prior_balanced",r) for r in ("prior_plain","prior_history_query","history_balanced","history_plain",*REFERENCES)]
PAIRS += [("prior_plain",r) for r in ("prior_final","history_plain")]
PAIRS += [("prior_history_query",r) for r in ("prior_final","history_balanced")]
PAIRS += [("history_balanced",r) for r in ("history_plain","fixed_H","ordinary_logit","prior_final","native","simple_refit")]
PAIRS += [("history_plain","fixed_H")]
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_logit":"Frozen logit",
        "fixed_H":"Frozen history","prior_final":"Frozen full-input prediction","prior_plain":"Full input + ordinary loss",
        "prior_balanced":"Full input + balanced loss","prior_history_query":"Balanced with history query",
        "history_balanced":"Strict history + balanced loss"}


def panels():
    q=raw(FIT)
    q["label"]=q.arm
    v=raw(FIRST).query("anchor=='prior_final'").assign(label="prior_balanced")
    plain=raw(ISOLATED).query("anchor=='prior_final' & layout=='isolated'").assign(label="prior_plain")
    q=pd.concat([q,v,plain],ignore_index=True)
    assert set(q.label)==set(CONFIGS) and set(q.seed)==set(SEEDS)
    assert not q.duplicated([*OBSERVATION,"seed"]).any()
    assert q.groupby(OBSERVATION).seed.nunique().eq(3).all()
    refs=raw(STRONG).query("scope=='reference' & arm in @REFERENCES").copy()
    refs["label"]=refs.arm
    assert set(refs.label)==set(REFERENCES)
    assert not refs.duplicated(OBSERVATION).any()
    # These coordinates are deterministic for all seeds, so keep their original timestamps.
    coord=["seconds","source_seconds","actual_dt_s","has_physical_dt"]
    coord=[x for x in coord if x in q]
    means=q.groupby(OBSERVATION,dropna=False,as_index=False)[list(METRICS_ALL)].mean()
    means=means.merge(q.loc[q.seed.eq(42),[*OBSERVATION,*coord]],on=OBSERVATION,how="left",validate="one_to_one")
    return q,refs,means


def pairs(q,refs):
    output=[]
    whole=pd.concat([q,refs],ignore_index=True)
    joint=whole[whole.has_physical_dt & ((whole.rate.eq(1)&whole.lead.mod(2).eq(0)) |
                                           (whole.rate.eq(2)&whole.lead.le(10)))].copy()
    joint["physical_lead"]=joint.lead.where(joint.rate.eq(2),joint.lead//2)
    assert joint.groupby(["domain","file","boundary","label","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    for view,p,metrics in (("complete",whole,METRICS),("common",joint,("mse",))):
        grouped=p.groupby(["checkpoint","domain","rate","file","label"],as_index=False)[list(metrics)].mean()
        for k,stage in grouped.assign(clock=grouped.rate).groupby("checkpoint"):
            for metric in metrics:
                for a,b in PAIRS:
                    output.extend(dict(view=view,checkpoint=k,metric=metric,arm=a,reference=b,**x)
                                  for x in compare(stage,metric,a,b))
    return output


def opportunities(q,refs):
    combined=pd.concat([q,refs],ignore_index=True)
    keys=["domain","rate","file","origin","member","checkpoint"]
    u=combined.groupby([*keys,"label"]).mse.mean().unstack("label")
    u["native_better_than_fixed_H"]=u["native"]<u["fixed_H"]
    u["frozen_prior_better_than_fixed_H"]=u["prior_final"]<u["fixed_H"]
    u["native_candidate_better_than_history_candidate"]=u["prior_balanced"]<u["history_balanced"]
    u.to_csv(OUT/"window_opportunities.csv")


def figures(q,refs):
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    table=pd.concat([q,refs],ignore_index=True)
    table=table[table.checkpoint.eq(640)&table.label.isin(LABELS)]
    curves=[]
    for (d,r),s in table.groupby(["domain","rate"]):
        points=s.groupby(["file","label","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
        assert points.index.tolist()==list(range(1,21)) and set(points)==set(LABELS)
        render(points,LABELS,folder/f"{d}_rate{r}")
        curves.append(points.assign(domain=d,rate=r).reset_index())
    pd.concat(curves,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    images=list(folder.glob("*.png"))
    assert len(images)==18 and all(Image.open(p).size==(1500,600) for p in images)


def main():
    OUT.mkdir(exist_ok=True)
    p,r,means=panels()
    bouts=[]
    for seed in SEEDS:
        bouts.extend(dict(seed=str(seed),**x) for x in pairs(p[p.seed.eq(seed)],r))
    bouts.extend(dict(seed="three_seed",**x) for x in pairs(means,r))
    ans=pd.DataFrame(bouts)
    ans.to_csv(OUT/"paired.csv",index=False)
    by_file=pd.concat([p,r],ignore_index=True).groupby(["domain","rate","checkpoint","seed","label","file"])[list(METRICS_ALL)].mean()
    by_file.to_csv(OUT/"file_scores.csv")
    by_file.groupby(level=[0,1,2,3,4]).mean().to_csv(OUT/"domain_absolute.csv")
    opportunities(means,r)
    figures(means,r)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),new=sha_file(FIT/"receipt.json"),original=sha_file(FIRST/"receipt.json"),
          original_isolated=sha_file(ISOLATED/"receipt.json"),references=sha_file(STRONG/"receipt.json"),
          joint_seed_estimator="average errors at the same window and lead before file bootstrap",paired_rows=len(ans),
          new_native_denoises=0,products={str(a.relative_to(OUT)):sha_file(a) for a in OUT.rglob("*") if a.is_file() and a.name!="receipt.json"}))
    view=ans.query("view=='complete' & domain=='macro' & checkpoint==640 & metric=='mse'")
    print(view[["seed","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
