"""Score frozen physical-frame residual decoders, matched by original file."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from decompose_leads import OUT as DECOMP, apply_rate
from kinematics_data import digest
from lead_transition_model import ARMS
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from score_prefix import tensor_hash
from train_lead_transition import HERE, OUT, Issued, LeadPanel, restore
from train_prefix import COMPRESS, configure
from train_target_support import HERE as PREVIOUS

COMPETITORS=("wide","stacked","fit_clock","native","simple_refit","strong_native","wide_history","free_convex")
LABELS=dict(native="Native",simple_refit="SimpleRes",wide="Frozen wide",stacked="Earlier stacked",
            direct="Free field",smoothed="Temporally decoded field",edge="Transition decoder",
            edge_proxy="Transition, history query")


def paired(frame):
    out=[]
    for panel,a in frame.groupby("panel"):
        for scope,p in (("whole",a),("common_clock",shared_clock(a))):
            for r,v in [("all",p),*((str(k),d) for k,d in p.groupby("rate"))]:
                for s,f in [(0,v),*v.groupby("seed")]:
                    names=METRICS if scope=="whole" else ("mse",)
                    means=f.groupby(["group","file","arm"])[list(names)].mean()
                    for metric in names:
                        w=means[metric].unstack("arm")
                        for arm in (*ARMS,"fit_clock"):
                            for ref in (*COMPETITORS,*ARMS):
                                if ref==arm or ref not in w:
                                    continue
                                pair=w[[arm,ref]].dropna()
                                score=boot(pair,gain)
                                if score:
                                    out.append(dict(panel=panel,scope=scope,rate=r,seed=s,metric=metric,
                                               arm=arm,reference=ref,improved_files=int(pair[arm].lt(pair[ref]).sum()),
                                               **score))
    return pd.DataFrame(out)


@torch.no_grad()
def issue_score(seed,name,source_clock):
    panel=LeadPanel(name,seed)
    panel.prepare(Issued(seed,stack=True))
    models=restore(seed)
    predictions={arm:panel.issue(m,arm) for arm,m in models.items()}
    predictions.update(wide=panel.base,stacked=panel.stack)
    clock=pd.Series({(int(r),i+1):v for r,values in source_clock.items() for i,v in enumerate(values)})
    predictions["fit_clock"]=apply_rate(clock,panel.idx,panel.stack,panel.base)
    fingerprints={k:tensor_hash(k,p) for k,p in predictions.items()}
    panel.target()
    raw=pd.DataFrame([dict(r,seed=seed,checkpoint=600 if arm in ARMS else 0)
                      for arm,v in predictions.items() for r in rows(panel.meta,arm,v,panel.truth,panel.base)])
    return raw,fingerprints


def manifest_inputs():
    source=PREVIOUS/"capacity_results"
    capacity=read_json(source/"receipt.json")
    scores=source/"leads.csv.gz"
    assert digest(scores)==capacity["raw"]
    old=pd.read_csv(scores)
    wide=old[old.checkpoint.eq(1200)&old.arm.eq("wide_native")]
    history=old[old.checkpoint.eq(1200)&old.arm.eq("wide_history")]
    references=PREVIOUS/"results"
    ref=references/"physical_leads.csv.gz"
    assert digest(ref)==read_json(references/"receipt.json")["products"][ref.name]
    scored=pd.read_csv(ref)
    use=scored[scored.arm.isin(("native","simple_refit","strong_native","free_convex"))]
    return wide,pd.concat((history,use),ignore_index=True),digest(source/"receipt.json")


def main(seeds,replay):
    configure()
    source,refs,identity=manifest_inputs()
    lock=read_json(DECOMP/"receipt.json")
    dest=HERE/("results" if replay else "screen")
    dest.mkdir(exist_ok=True)
    records=[]
    claims={}
    panels=("source_held","registered_replay") if replay else ("source_held",)
    base_keys=[*KEYS,"lead"]
    for seed in seeds:
        for name in panels:
            z,claims[f"{seed}/{name}"]=issue_score(seed,name,lock["source_fit_clock"][str(seed)])
            expected=source[source.seed.eq(seed)&source.panel.eq(name)].set_index(base_keys).mse.sort_index()
            actual=z[z.arm.eq("wide")].set_index(base_keys).mse.sort_index()
            assert actual.index.equals(expected.index)
            assert (actual-expected).abs().max()<1e-7
            r=refs[refs.seed.eq(seed)&refs.panel.eq(name)]
            records.append(pd.concat([z,r],ignore_index=True))
    t=pd.concat(records,ignore_index=True)
    keys=t.groupby([*KEYS,"seed","arm"]).lead
    assert keys.size().eq(20).all() and keys.nunique().eq(20).all()
    t.to_csv(dest/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    full=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),
                  late5=t.mse.where(t.lead.ge(16)))
    compares=paired(full)
    compares.to_csv(dest/"paired.csv",index=False)
    g=t.groupby(["panel","rate","file","arm","lead"]).mse.mean()
    g=g.groupby(level=["panel","rate","arm","lead"]).mean().reset_index()
    g.to_csv(dest/"curves.csv",index=False)
    for (panel,rate),q in g.groupby(["panel","rate"]):
        render(q.pivot(index="lead",columns="arm",values="mse"),LABELS,dest/f"{panel}_rate{rate}")
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),initial_reference=identity,
          decomposition=digest(DECOMP/"receipt.json"),issued_observed_only=claims,
          freeze={str(s):digest(OUT/str(s)/"freeze.json") for s in seeds},
          products={p.name:digest(p) for p in dest.iterdir() if p.name!="receipt.json"},
          physical_leads=len(t),new_native_denoises=0,independent_confirmation_opened=0))
    show=compares[compares.scope.eq("whole")&compares.rate.eq("all")&compares.seed.eq(0)&
                  compares.metric.isin(["mse","first","lag1"])&compares.reference.isin(["wide","direct","smoothed"])]
    print(show[["panel","metric","arm","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    main(a.seeds,a.replay)
