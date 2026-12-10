"""File-paired scoring of the replicated unrestricted residual controls."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from calibrated_centers import calibrated_panels
from fit_calibrated_free import OUT as FIT,ROOT,SEEDS
from fit_calibrated_deformation import OUT as FIRST
from analyze_alignment import render
from score_calibrated_deformation import load_leads
from score_coverage import compare
from score_external import METRICS
from run_innovations import read_json

OUT=ROOT/"free_score"
REF=("calibrated","calibrated_three_seeds","native","simple_refit","prior_final","fixed_H","ordinary_logit","linear","empirical")
PAIRS=[("free_field",r) for r in (*REF,"history_free","strict_free","magnitude")]
PAIRS += [("history_free","calibrated"),("magnitude","calibrated"),("strict_free","fixed_H")]
FIGS={"native":"Native DiPred","simple_refit":"SimpleRes","calibrated":"Released motion","free_field":"Free correction",
      "history_free":"Same point, history query","strict_free":"Strict history correction","magnitude":"Only motion scaling"}


def comparisons(q):
    common=q[((q.rate.eq(1)&q.lead.mod(2).eq(0))|(q.rate.eq(2)&q.lead.le(10)))].copy()
    common["physical_lead"]=common.lead.where(common.rate.eq(2),common.lead//2)
    assert common.groupby(["role","file","boundary","checkpoint","label","physical_lead"]).rate.nunique().eq(2).all()
    rows=[]
    for view,r,metrics in (("complete",q,METRICS),("common",common,("mse",))):
        t=r.assign(clock=r.rate)
        i=["checkpoint","domain","role","file","clock","label"]
        f=t.groupby(i,as_index=False)[list(metrics)].mean()
        for (role,s),g in f.groupby(["role","checkpoint"]):
            for m in metrics:
                for a,b in PAIRS:
                    rows.extend(dict(role=role,checkpoint=s,view=view,metric=m,arm=a,reference=b,**v)
                                for v in compare(g,m,a,b) if v["domain"]!="macro")
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    source=FIT/"physical_leads.csv.gz"
    proof=read_json(FIT/"receipt.json")
    assert proof["products"][source.name]==sha_file(source)
    q=pd.read_csv(source).assign(label=lambda v:v.arm)
    p=calibrated_panels()
    refs=load_leads(p).query("label in @REF").copy()
    i=["domain","role","file","origin","boundary","member","rate","label","checkpoint","lead"]
    assert q.groupby(i).seed.nunique().eq(3).all()
    has=q.groupby(i,as_index=False)[list(METRICS)].mean()
    z=[]
    for seed in SEEDS:
        v=pd.concat([q[q.seed.eq(seed)],refs],ignore_index=True)
        z.extend(dict(seed=str(seed),**row) for row in comparisons(v))
    full=pd.concat([has,refs],ignore_index=True)
    z.extend(dict(seed="three_seed",**row) for row in comparisons(full))
    score=pd.DataFrame(z)
    score.to_csv(OUT/"paired.csv",index=False)
    a=pd.concat([q,refs],ignore_index=True)
    a.groupby(["role","seed","rate","checkpoint","label","file"])[list(METRICS)].mean().to_csv(OUT/"file_scores.csv")
    effect=pd.read_csv(FIT/"utility.csv.gz")
    keys=["role","arm","checkpoint","rate","file","seed"]
    grouped=effect.groupby(keys)[["baseline","twice_dot","energy"]].mean().groupby(level=keys[:-2]).mean()
    grouped.assign(alignment_pct=100*grouped.twice_dot/grouped.baseline,energy_pct=100*grouped.energy/grouped.baseline).to_csv(OUT/"signed.csv")
    figs=OUT/"figures"
    figs.mkdir(exist_ok=True)
    rows=[]
    for (role,rate),g in full.query("checkpoint==640")[full.query("checkpoint==640").label.isin(FIGS)].groupby(["role","rate"]):
        a=g.groupby(["file","label","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack("label")
        assert a.index.tolist()==list(range(1,21)) and set(a)==set(FIGS)
        render(a,FIGS,figs/f"{role}_rate{rate}")
        rows.append(a.assign(role=role,rate=rate).reset_index())
    pd.concat(rows,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    charts=list(figs.glob("*.png"))
    assert len(charts)==8 and all(Image.open(p).size==(1500,600) for p in charts)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),references=sha_file(FIRST/"receipt.json"),
          new_native_denoises=0,products={str(p.relative_to(OUT)):sha_file(p) for p in OUT.rglob("*") if p.is_file() and p.name!="receipt.json"}))
    print(score.query("view=='complete' & checkpoint==640 & metric=='mse' & rate==0 & seed=='three_seed'")[[
          "role","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
