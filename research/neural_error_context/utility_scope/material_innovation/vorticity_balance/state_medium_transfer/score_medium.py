"""Score matched medium training, absolute errors and a source-by-recurrence contrast."""

import argparse
import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt
from fit_medium_transfer import MODES,OUT as FIT,ROLES,ROOT,STEPS
from medium_matching import DIMENSIONS
from physical_scores import fit_scores
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP

LABS={"measured_recurrent_seed":"Measured recurrent","numerical_recurrent_seed":"Numerical recurrent",
      "mixed_recurrent_seed":"Joint recurrent","mixed_parallel_seed":"Joint parallel",
      "strong_fixed":"Frozen strong direct","seed_only":"Fixed first frame",
      "native":"Native DiPred","simple_refit":"SimpleRes"}
METRICS=("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluctuation","fluct_corr")


def phases(data):
    bulk=data.groupby(["scope","group","file","rate","arm","checkpoint"],as_index=False)[list(METRICS)].mean()
    return bulk


def ordered_pairs(raw):
    have=set(raw.arm)
    couple={*(("mixed_"+a,"measured_"+a) for a in MODES),*(("mixed_"+a,"numerical_"+a) for a in MODES),
            *(("measured_"+a,"numerical_"+a) for a in MODES),
            *((r+"_recurrent_seed",r+"_parallel_seed") for r in ROLES)}
    for source in ROLES:
        for variant in MODES:
            name=source+"_"+variant
            couple.update((name,b) for b in ("strong_fixed","seed_only","joint_ref_"+source))
    couple.update((r+"_recurrent_seed",a) for r in ROLES for a in ("native","simple_refit","joint_ref_mixed"))
    return sorted((a,b) for a,b in couple if a in have and b in have)


def within_stratum(raw,pairs):
    rows=[]
    q=raw[raw.checkpoint.isin((0,960))]
    masks={"first_five":q.lead.le(5),"early_after_seed":q.lead.between(2,5),
           "last_five":q.lead.ge(16),"common_40_to_120ms":q.seconds.round(8).isin((.04,.08,.12))}
    for tag,mask in masks.items():
        for (scope,rate),p in q[mask].groupby(["scope","rate"]):
            by_track=p.groupby(["group","file","arm"]).mse.mean().unstack("arm")
            for a,b in pairs:
                if {a,b}<=set(by_track):
                    rows.append(dict(scope=scope,rate=rate,view=tag,arm=a,reference=b,
                                     **boot(by_track[[a,b]],gain)))
    return pd.DataFrame(rows)


def factor(raw):
    frames=phases(raw[raw.checkpoint.eq(960)])
    keep={f"{r}_{a}" for r in ROLES for a in MODES}
    if not keep<=set(frames.arm):
        return pd.DataFrame(columns=["scope","rate","metric","contrast","m2_s2","file_lo","file_hi"])
    records=[]
    for (scope,rate),p in frames.groupby(["scope","rate"]):
        for m in ("mse","dynamic","lag1"):
            t=p.pivot(index=["group","file"],columns="arm",values=m)
            all_change={r: (t[f"{r}_parallel_seed"]-t[f"{r}_recurrent_seed"]) for r in ROLES}
            effects={"mixed_minus_measured":all_change["mixed"]-all_change["measured"],
                     "mixed_minus_numeric":all_change["mixed"]-all_change["numerical"]}
            for kind,values in effects.items():
                rng=np.random.default_rng(9589)
                draw=rng.integers(0,len(values),size=(4000,len(values)))
                lo,hi=np.quantile(values.to_numpy()[draw].mean(1),[.025,.975])
                records.append(dict(scope=scope,rate=rate,metric=m,contrast=kind,m2_s2=values.mean(),
                                    file_lo=lo,file_hi=hi,files=len(values)))
    return pd.DataFrame(records)


def pairing_report(source):
    rows=[]
    for fold,part in source.groupby("fold"):
        for name in DIMENSIONS:
            a,b=(part[f"{mode}_{name}"].to_numpy() for mode in ("measured","numerical"))
            ratio=np.log(b/a)
            rows.append(dict(fold=fold,feature=name,original_slots=part.pair.nunique(),paired_origins=len(part),
                             median_ratio=float(np.exp(np.median(ratio))),harmonized_25pct=float(np.exp(np.quantile(ratio,.25))),
                             harmonized_75pct=float(np.exp(np.quantile(ratio,.75))),median_distance=part.window_match_cost.median()))
    return pd.DataFrame(rows)


def pictures(raw,out):
    chosen=raw[raw.checkpoint.isin((0,960))&raw.arm.isin(LABS)]
    data=[]
    for (scope,rate),p in chosen.groupby(["scope","rate"]):
        curve=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert curve.index.tolist()==list(range(1,21))
        render(curve,{a:v for a,v in LABS.items() if a in curve},out/f"{scope}_{rate}")
        data.append(curve.reset_index().assign(scope=scope,rate=rate))
    pd.concat(data,ignore_index=True).to_csv(out/"curves.csv",index=False)
    all_png=list(out.glob("*.png"))
    assert len(all_png)==4*raw.scope.nunique() and all(Image.open(x).size==(1500,600) for x in all_png)


def run(seeds):
    data=[]
    for seed in seeds:
        source=checked(FIT/str(seed),"physical_leads.csv.gz")
        assert source.seed.eq(seed).all()
        data.append(source)
    numeric_base=ROOT/"simple_numeric"
    issued=checked(numeric_base,"physical_leads.csv.gz")
    raw=pd.concat(data,ignore_index=True)
    legal_keys=["scope","fold","file","boundary","rate","lead"]
    first_seed=seeds[0]
    older=raw.query("seed==@first_seed and arm=='native' and scope!='measured_original'")
    newer=issued.query("arm=='native'")
    witness=older.merge(newer,on=legal_keys,validate="one_to_one")
    assert len(witness)==len(older)==len(newer)
    assert (witness.mse_x-witness.mse_y).abs().max()<1e-8
    simple=issued.query("arm=='simple_refit'").drop(columns="seed")
    merged=[]
    for seed,piece in zip(seeds,data):
        have=piece.query("arm=='simple_refit'")[legal_keys+["mse"]]
        supplemented=simple.merge(have.rename(columns={"mse":"known_mse"}),on=legal_keys,how="left",validate="one_to_one")
        together=supplemented[supplemented.known_mse.notna()]
        assert (together.mse-together.known_mse).abs().max()<1e-8
        missing=supplemented[supplemented.known_mse.isna()].drop(columns="known_mse")
        merged.append(pd.concat((piece,missing.assign(seed=seed)),ignore_index=True))
    data=merged
    raw=pd.concat(data,ignore_index=True)
    k=["scope","file","boundary","rate","seed","arm","checkpoint"]
    ref=raw.query("arm=='seed_only' and lead==1")
    acquired=raw[(raw.checkpoint.gt(0)|raw.arm.str.startswith("joint_ref_"))&raw.lead.eq(1)]
    equal=acquired.merge(
        ref[legal_keys+["seed","mse"]],on=legal_keys+["seed"],validate="many_to_one",
    )
    assert len(equal)==len(acquired) and (equal.mse_x==equal.mse_y).all()
    assert not raw.duplicated(k+["lead"]).any() and raw.groupby(k).lead.nunique().eq(20).all()
    out=ROOT/"score"/"_".join(map(str,seeds))
    out.mkdir(exist_ok=True,parents=True)
    pairs=ordered_pairs(raw)
    result=fit_scores(raw,pairs,STEPS)
    result.to_csv(out/"paired.csv",index=False)
    if len(seeds)>1:
        for seed,p in zip(seeds,data):
            fit_scores(p,pairs,(960,)).to_csv(out/f"seed_{seed}.csv",index=False)
    phases(raw).to_csv(out/"original_scores.csv",index=False)
    within_stratum(raw,pairs).to_csv(out/"interval_paired.csv",index=False)
    factor(raw).to_csv(out/"recurrence_interaction.csv",index=False)
    pairs_source=checked(FIT/str(seeds[0]),"source_matches.csv")
    for seed in seeds[1:]:
        assert pairs_source.equals(checked(FIT/str(seed),"source_matches.csv"))
    pairing_report(pairs_source).to_csv(out/"source_composition.csv",index=False)
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pictures(raw,out)
    save_receipt(out,"receipt.json",code=sha_file(__file__),fits={str(s):sha_file(FIT/str(s)/"receipt.json") for s in seeds},
                 numerical_simple=sha_file(numeric_base/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    q=result.query("checkpoint==960 and view=='full' and metric=='mse' and rate==0")
    print(q[["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    o=parser.parse_args()
    run(o.seeds)
