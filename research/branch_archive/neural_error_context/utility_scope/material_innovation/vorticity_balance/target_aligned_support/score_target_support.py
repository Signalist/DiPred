"""Collect full physical lead scores, matched contrasts and freeze receipts."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from issue_target_support import restore
from kinematics_data import digest
from motion_controls import SEEDS
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from score_prefix import tensor_hash
from target_support_model import ARMS
from train_prefix import COMPRESS, HERE as PREVIOUS, configure
from train_target_support import HERE, OUT, FrozenForecast, TargetPanel

LABELS=dict(native="Native",simple_refit="SimpleRes",strong_native="Strong Native-aware",
            incumbent="Frozen no-update",raw="Matched raw",absolute="Absolute support",
            mispaired="Mismatched support",signed="Signed support")
BASELINES=("native","simple_refit","strong_native","strict_history","free_convex","fit_blend",
           "inverse_auxiliary","frozen","one_step","ridge","no_step")


@torch.no_grad()
def score(seed,panel,previous):
    models=restore(seed)
    p=TargetPanel(panel,seed)
    p.prepare(FrozenForecast(seed))
    predicted={arm:p.issue(model,arm) for arm,model in models.items()}
    predicted["incumbent"]=p.base
    fingerprints={k:tensor_hash(k,v) for k,v in predicted.items()}
    p.target()
    physical=[r for k,v in predicted.items() for r in p.score(k,v,600)]
    actual=pd.DataFrame(physical).assign(seed=seed)
    refs=previous.loc[previous.panel.eq(panel)&previous.seed.eq(seed)&previous.arm.isin(BASELINES)]
    keys=[*KEYS,"lead"]
    original=refs[refs.arm.eq("no_step")].set_index(keys).mse.sort_index()
    reproduction=actual[actual.arm.eq("incumbent")].set_index(keys).mse.sort_index()
    assert original.index.equals(reproduction.index)
    delta=(reproduction-original).abs().max()
    assert delta<1e-7
    return pd.concat([actual,refs.loc[refs.arm.ne("no_step")]],ignore_index=True),dict(
        issued=fingerprints, incumbent_mse_max_error=float(delta))


def paired(rows):
    results=[]
    for panel,p in rows.groupby("panel"):
        for scope,sub in (("whole",p),("common_clock",shared_clock(p))):
            for rate,t in [("all",sub),*((str(k),v) for k,v in sub.groupby("rate"))]:
                for seed,f in [(0,t),*t.groupby("seed")]:
                    metrics=METRICS if scope=="whole" else ("mse",)
                    table=f.groupby(["group","file","arm"])[list(metrics)].mean()
                    for metric in metrics:
                        d=table[metric].unstack("arm")
                        for arm in ARMS:
                            for base in (*BASELINES[:-1],"incumbent",*ARMS):
                                if base==arm:
                                    continue
                                pairs=d[[arm,base]].dropna()
                                result=boot(pairs,gain)
                                if result:
                                    results.append(dict(panel=panel,scope=scope,rate=rate,seed=int(seed),metric=metric,
                                                   arm=arm,reference=base,improved_files=int(pairs[arm].lt(pairs[base]).sum()),
                                                   **result))
    return pd.DataFrame(results)


def main(seeds,replay):
    configure()
    source=PREVIOUS/"results"
    source_path=source/"physical_leads.csv.gz"
    assert digest(source_path)==read_json(source/"receipt.json")["products"][source_path.name]
    previous=pd.read_csv(source_path)
    dest=HERE/("results" if replay else "screen")
    dest.mkdir(exist_ok=True)
    panels=("source_held","registered_replay") if replay else ("source_held",)
    f,pins=[],{}
    for seed in seeds:
        for panel in panels:
            raw,proof=score(seed,panel,previous)
            f.append(raw)
            pins[f"{seed}/{panel}"]=proof
    full=pd.concat(f,ignore_index=True)
    assert full.groupby([*KEYS,"seed","arm"]).lead.nunique().eq(20).all()
    full.to_csv(dest/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    full=full.assign(first=full.mse.where(full.lead.eq(1)),early5=full.mse.where(full.lead.le(5)),
                     late5=full.mse.where(full.lead.ge(16)))
    comp=paired(full)
    comp.to_csv(dest/"paired.csv",index=False)
    per_file=full.groupby(["panel","rate","file","arm","lead"]).mse.mean()
    curve=per_file.groupby(level=["panel","rate","arm","lead"]).mean().reset_index()
    curve.to_csv(dest/"curves.csv",index=False)
    for (panel,rate),t in curve.groupby(["panel","rate"]):
        render(t.pivot(index="lead",columns="arm",values="mse"),LABELS,dest/f"{panel}_rate{rate}")
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),input=digest(source/"receipt.json"),seeds=seeds,
          freeze={str(s):digest(OUT/str(s)/"freeze.json") for s in seeds},observed_only_issues=pins,
          physical_leads=len(full),products={p.name:digest(p) for p in dest.iterdir() if p.name!="receipt.json"},
          new_native_denoises=0,independent_confirmation_opened=0))
    final=comp[comp.rate.eq("all")&comp.scope.eq("whole")&comp.seed.eq(0)&comp.metric.eq("mse")&
               comp.reference.isin(["incumbent","raw","mispaired"])]
    print(final[["panel","arm","reference","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    main(args.seeds,args.replay)
