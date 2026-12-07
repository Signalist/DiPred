"""Pair the replicated treatments and the lead-one changes by original file."""
import pandas as pd

from acquire_poitiers import sha_file,write
from fit_isolated_first import OUT as FIT,ROOT
from fit_strong_anchor import ANCHOR,OUT as STRONG
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS

OUT=ROOT/"isolated_score"
OBSERVATION=["domain","rate","file","origin","member","boundary","lead","checkpoint","label"]
REF=[ANCHOR,"prior_final","fixed_H","native","simple_refit","strong_direct"]
PAIRS=[("k4",ANCHOR),("parallel",ANCHOR),("k4","parallel"),("parallel","prior_final"),("parallel","fixed_H")]
ISOLATION=[("logit_isolated",r) for r in ("parallel",ANCHOR,"prior_final","fixed_H")]
ISOLATION += [(a,r) for a in ("prior_regular","prior_isolated") for r in ("prior_final","fixed_H","parallel","simple_refit")]
ISOLATION += [("prior_isolated","prior_regular")]


def raw(root):
    file=root/"physical_leads.csv.gz"
    assert read_json(root/"receipt.json")["products"][file.name]==sha_file(file)
    return pd.read_csv(file)


def build():
    trial=raw(FIT)
    comparison=raw(STRONG)
    archive=comparison[comparison.scope.eq("reference") & comparison.arm.isin(REF)].copy()
    archive["label"]=archive.arm
    seed42=comparison[comparison.scope.eq("broad")].copy()
    seed42["label"]=seed42.arm
    trial["label"]=trial.arm
    trial.loc[trial.anchor.eq(ANCHOR)&trial.layout.eq("isolated"),"label"]="logit_isolated"
    prior=trial.anchor.eq("prior_final")
    trial.loc[prior,"label"]="prior_"+trial.loc[prior,"layout"]
    pair=pd.concat([trial,seed42],ignore_index=True)
    assert not pair.duplicated([*OBSERVATION,"seed"]).any()
    common=pair[pair.label.isin(("k4","parallel"))]
    assert common.groupby(OBSERVATION).seed.nunique().eq(3).all()
    aggregate=common.groupby(OBSERVATION,as_index=False)[list(METRICS)].mean()
    return pair,archive,aggregate


def evaluate(q,scope,seed,pairs,metrics=METRICS):
    rows=[]
    for checkpoint,ret in q.assign(clock=q.rate).groupby("checkpoint"):
        for metric in metrics:
            for arm,ref in pairs:
                rows.extend(dict(view=scope,seed=seed,checkpoint=checkpoint,metric=metric,arm=arm,reference=ref,**r)
                            for r in compare(ret,metric,arm,ref))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    pair,archive,aggregate=build()
    measures=[]
    for seed in (42,7,109):
        joined=pd.concat([pair[pair.seed.eq(seed)],archive],ignore_index=True)
        measures.extend(evaluate(joined,"complete",str(seed),[*PAIRS,*ISOLATION] if seed==42 else PAIRS))
        mask=joined.has_physical_dt & ((joined.rate.eq(1)&joined.lead.mod(2).eq(0))|(joined.rate.eq(2)&joined.lead.le(10)))
        if seed==42:
            q=joined[mask].copy()
            q["physical_lead"]=q.lead.where(q.rate.eq(2),q.lead//2)
            assert q.groupby(["domain","file","boundary","label","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
            measures.extend(evaluate(q,"common",str(seed),[*PAIRS,*ISOLATION],("mse",)))
    measures.extend(evaluate(pd.concat([aggregate,archive],ignore_index=True),"complete","three_seed",PAIRS))
    p=pd.DataFrame(measures)
    p.to_csv(OUT/"paired.csv",index=False)
    together=pd.concat([pair,archive],ignore_index=True)
    level=["domain","rate","checkpoint","label","seed"]
    all_keys=[*level,"file"]
    by_file=together.groupby(all_keys)[list(METRICS)+["fluctuation","fluct_corr"]].mean()
    by_file.to_csv(OUT/"file_scores.csv")
    by_file.groupby(level=level).mean().to_csv(OUT/"domain_absolute.csv")
    s=p.query("view=='complete' & checkpoint==640 & domain=='macro' & metric in ['mse','first','dynamic']")
    s.to_csv(OUT/"main_summary.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),base=sha_file(STRONG/"receipt.json"),
          three_seed_estimator="mean of seed MSE per case followed by same-file paired bootstrap",
          paired_rows=len(p),new_native_denoises=0,products={a.name:sha_file(a) for a in OUT.glob("*.csv")}))
    print(s[["seed","arm","reference","metric","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
