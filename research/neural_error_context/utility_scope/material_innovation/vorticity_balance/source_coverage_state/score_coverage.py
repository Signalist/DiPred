"""Pair file risks, preserving both cadences in every bootstrap draw."""
import numpy as np
import pandas as pd

from acquire_poitiers import sha_file,write
from fit_coverage import ARMS,BASE,OUT as FIT
from prepare_coverage import ROOT
from run_innovations import read_json
from score_external import GZIP,METRICS

OUT=ROOT/"score"
MAIN="broad/k4"
REFERENCES=("native_direct","history_direct","native","simple_refit","strong_direct","ordinary_logit",
            "ordinary_ridge","prior_final","fixed_H","empirical","fforma6")
PAIRS=tuple((MAIN,r) for r in (*REFERENCES,"broad/parallel","broad/rotate_input","broad/history","narrow/k4"))
PAIRS+=tuple((f"broad/{a}",f"narrow/{a}") for a in ARMS if a!="k4")
PAIRS+=tuple((f"{q}/{a}",r) for q in ("narrow","broad") for a,r in (
    ("k4",f"{q}/parallel"),("k4",f"{q}/rotate_input"),("parallel",BASE),("rotate_input",BASE),
    ("history","history_direct")) if (f"{q}/{a}",r) not in PAIRS)


def effects(sample):
    m=sample.mean(axis=1)
    return 100*(1-m[...,0]/np.maximum(m[...,1],1e-20))


def packed(q,metric,a,b):
    tab=q[q.label.isin((a,b))].groupby(["domain","file","clock","label"])[metric].mean().unstack()
    missing=tab[[a,b]].isna()
    assert not missing.any().any()
    t=tab[[a,b]].unstack("clock")
    return {d:v.to_numpy().reshape(len(v),2,-1).transpose(0,2,1) for d,v in t.groupby(level=0)}


def compare(q,metric,a,b,salt=702):
    pairs=packed(q,metric,a,b)
    stats=[]
    draw_groups=[]
    gen=np.random.default_rng(salt)
    for d,p in pairs.items():
        domains=q[q.domain.eq(d)]
        clocks=sorted(domains.clock.unique().tolist())
        # Some dataframes have absent rate columns in a domain. Retain only its actual rates.
        if p.shape[1]!=len(clocks):
            p=p[:,clock_positions(q,clocks)]
        assert np.isfinite(p).all()
        draw=p[gen.integers(0,len(p),size=(2400,len(p)))]
        values=effects(draw)
        absolute=p.mean(axis=0)
        for j,clock in enumerate(clocks):
            v=values[:,j]
            stats.append(dict(domain=d,rate=clock,effect_pct=float(100*(1-absolute[j,0]/absolute[j,1])),
                              file_lo=float(np.quantile(v,.025)),file_hi=float(np.quantile(v,.975)),
                              candidate_mse=float(absolute[j,0]),reference_mse=float(absolute[j,1]),files=len(p)))
        agg=values.mean(axis=1)
        domain_effect=100*(1-absolute[:,0]/absolute[:,1]).mean()
        stats.append(dict(domain=d,rate=0,effect_pct=domain_effect,file_lo=float(np.quantile(agg,.025)),
                          file_hi=float(np.quantile(agg,.975)),candidate_mse=float(absolute[:,0].mean()),
                          reference_mse=float(absolute[:,1].mean()),files=len(p)))
        draw_groups.append(agg)
    t=np.stack(draw_groups).mean(axis=0)
    values=[x for x in stats if x["rate"]==0]
    all_scores=dict(domain="macro",rate=0,effect_pct=float(np.mean([x["effect_pct"] for x in values])),
                    file_lo=float(np.quantile(t,.025)),file_hi=float(np.quantile(t,.975)),
                    candidate_mse=float(np.mean([x["candidate_mse"] for x in values])),
                    reference_mse=float(np.mean([x["reference_mse"] for x in values])),files=sum(x["files"] for x in values))
    return [*stats,all_scores]


def clock_positions(q,clocks):
    all_=sorted(q.clock.unique().tolist())
    return [all_.index(c) for c in clocks]


def main():
    OUT.mkdir(exist_ok=True)
    p=FIT/"physical_leads.csv.gz"
    note=p.parent/"receipt.json"
    r=read_json(note)
    assert r["products"][p.name]==sha_file(p)
    raw=pd.read_csv(p)
    raw["label"]=raw.arm.where(raw.scope.eq("reference"),raw.scope+"/"+raw.arm)
    shared=raw[raw.has_physical_dt & ((raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10)))].copy()
    shared["physical_lead"]=np.where(shared.rate.eq(1),shared.lead//2,shared.lead)
    assert shared.groupby(["domain","file","boundary","label","seed","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    shared.to_csv(OUT/"shared_leads.csv.gz",index=False,compression=GZIP)
    rows=[]
    for scope,q in (("complete",raw),("common",shared)):
        q=q.assign(clock=q.rate)
        for stage,f in q.groupby("checkpoint"):
            for name in METRICS if scope=="complete" else ("mse",):
                for a,r in PAIRS:
                    result=compare(f,name,a,r)
                    rows.extend(dict(scope=scope,checkpoint=stage,metric=name,arm=a,reference=r,**v) for v in result)
    output=pd.DataFrame(rows)
    output.to_csv(OUT/"paired.csv",index=False)
    print(output.query("scope=='complete' & domain=='macro' & metric=='mse'")[[
        "checkpoint","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    keys=["domain","rate","checkpoint","label"]
    by_window=raw.groupby([*keys,"file","origin"])[[*METRICS,"fluctuation","fluct_corr"]].mean().reset_index()
    by_file=by_window.groupby([*keys,"file"])[[*METRICS,"fluctuation","fluct_corr"]].mean().reset_index()
    by_file.to_csv(OUT/"file_scores.csv",index=False)
    by_file.groupby(keys)[[*METRICS,"fluctuation","fluct_corr"]].mean().reset_index().to_csv(OUT/"domain_absolute.csv",index=False)
    u=pd.read_csv(FIT/"utility.csv.gz")
    source_diagnostics=[]
    for (phase,scope,arm,step,d),v in u.groupby(["phase","scope","arm","step","domain"]):
        file=v.groupby("file")[["baseline","mse","dot","energy"]].mean()
        r=file.mean()
        source_diagnostics.append(dict(phase=phase,scope=scope,arm=arm,step=step,domain=d,originals=len(file),
                                       result_pct=100*(1-r.mse/r.baseline),
                                       twice_alignment_pct=200*r["dot"]/r.baseline,energy_pct=100*r.energy/r.baseline))
    pd.DataFrame(source_diagnostics).to_csv(OUT/"signed_utility.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(note),dep_rows=len(raw),paired_rows=len(output),
          native_denoises=0,products={k.name:sha_file(k) for k in OUT.iterdir() if k.name!="receipt.json"}))


if __name__=="__main__":
    main()
