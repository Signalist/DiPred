"""Repeat both two-anchor training arms using seeds 7, 42, and 109."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from crossfit_readout import LOCK, ROOT, STEPS, fit, query_inputs, readout, score_rows, source_panel
from episode_data import Support
from leave_file import OUT as LEAVE, SPEC
from load_signal import ROOT as PREVIOUS
from mixed_anchors import DESIGNS, MODES, OUT as PILOT, mixed_inputs, mixing_schedule
from ridge_data import FOLDS
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"mixed_replication"
SEEDS=(7,42,109)
NATIVE=("cross_and_seen_native","seen_and_outer_native")
PAIRS=(
    (NATIVE[0],"cross_and_seen_zero"),(NATIVE[1],"seen_and_outer_zero"),
    (NATIVE[1],NATIVE[0]),(NATIVE[1],"frozen_history"),(NATIVE[0],"frozen_history"),
    (NATIVE[1],"ordinary_ridge"),(NATIVE[1],"prior_final"),
    (NATIVE[1],"simple_refit"),(NATIVE[1],"source_scalar"),
)


def order_for(n,seed):
    result=[[i+(n if (j+k)%2 else 0) for k,i in enumerate(batch)]
            for j,batch in enumerate(schedule(list(range(n)),seed))]
    assert all(sum(i>=n for i in b)==4 and len({i%n for i in b})==8 for b in result)
    if seed==42:
        assert result==mixing_schedule(n)
    return result


def folder(fold,arm,mode,seed):
    return OUT/f"{seed}_{fold}_{arm}_{mode}"


def operate(panel,fold,seed):
    a,b,record,(k,v),(jk,jv)=panel
    seen=record["matched_seen"]
    baseline={"cross_and_seen":record["crossfit"],"seen_and_outer":a.anchor}
    order=order_for(len(a.rows),seed)
    for arm,other in baseline.items():
        for mode in MODES:
            features,center,y=mixed_inputs(a,seen,other,k,v,mode)
            fit(features,center,y,order,folder(fold,arm,mode,seed),seed)
            print(seed,fold,arm,mode,"trained",flush=True)
    rows=[]
    for step in STEPS:
        predicts={}
        for mode in MODES:
            target=query_inputs(b,b.anchor,jk,jv,mode)
            for name in DESIGNS:
                predicts[f"{name}_{mode}"]=readout(target,b.anchor,folder(fold,name,mode,seed),step)
        predicts.update({n:v.cpu() for n,v in b.competitors.items()})
        predicts.update(frozen_history=b.anchor.cpu(),native=b.native.cpu())
        rows.extend(score_rows(b,predicts,seed,step))
    return rows


def summarize(table):
    result=[]
    for rate,rows in ((0,table),*table.groupby("rate")):
        for step,frame in rows.groupby("checkpoint"):
            for seed,d in ((0,frame),*frame.groupby("seed")):
                for m in METRICS:
                    wide=d.groupby(["group","file","arm"])[m].mean().unstack()
                    assert len(wide)==16
                    for a,b in PAIRS:
                        data=wide[[a,b]]
                        result.append(dict(rate=rate,checkpoint=step,seed=seed,metric=m,arm=a,
                                           reference=b,files_won=int(data[a].lt(data[b]).sum()),**boot(data,gain)))
    return pd.DataFrame(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(7,109),action="append")
    args=parser.parse_args()
    seeds=sorted(set(args.seed or [7,109]))
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    lock=OUT/"definition.json"
    reference=LEAVE/"anchor_issue.json"
    phase=PILOT/"receipt.json"
    scalar=PREVIOUS/"block_utility"/"receipt.json"
    proof=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"REPLICATE_MIXED.md"),
               model_lock=sha_file(LOCK),anchors=sha_file(reference),pilot=sha_file(phase),source_scalar=sha_file(scalar),
               inner_holdout="original file",primary_seeds=list(SEEDS),native_calls=0)
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock,proof)
    path=CACHE/f"dipred-file-omission-{sha_file(SPEC)[:19]}.pt"
    assert read_json(reference)["tensor"]==sha_file(path) and read_json(reference)["mapping"]==sha_file(SPEC)
    bank=torch.load(path,map_location="cpu",weights_only=False)
    blob,y,frozen=binding()
    helper=Support()
    panels=[source_panel(blob,y,frozen,bank,helper,f) for f in range(len(FOLDS))]
    fresh=[]
    for seed in seeds:
        for f,panel in enumerate(panels):
            fresh.extend(operate(panel,f,seed))
    raw=pd.DataFrame(fresh)
    old=PILOT/"physical_leads.csv.gz"
    assert read_json(phase)["products"][old.name]==sha_file(old)
    f=pd.read_csv(old)
    keep=set(raw.arm)
    combined=pd.concat([raw,f[f.arm.isin(keep)]],ignore_index=True)
    scalar_raw=scalar.parent/"physical_leads.csv.gz"
    assert read_json(scalar)["products"][scalar_raw.name]==sha_file(scalar_raw)
    fixed=pd.read_csv(scalar_raw).query('arm=="source_scalar"')
    assert len(fixed)==64*20
    additions=[fixed.assign(seed=seed,checkpoint=step) for seed in [42,*seeds] for step in STEPS]
    combined=pd.concat([combined,*additions],ignore_index=True)
    key=["file","origin","rate","seed","arm","checkpoint"]
    assert not combined.duplicated([*key,"lead"]).any() and combined.groupby(key).lead.nunique().eq(20).all()
    combined=combined.assign(first=combined.mse.where(combined.lead.eq(1)),
                             early5=combined.mse.where(combined.lead.le(5)),late5=combined.mse.where(combined.lead.ge(16)))
    target=OUT if len(seeds)==2 else OUT/f"with_{seeds[0]}"
    target.mkdir(exist_ok=True)
    combined.to_csv(target/"physical_leads.csv.gz",index=False,compression=GZIP)
    out=summarize(combined)
    out.to_csv(target/"paired.csv",index=False)
    write(target/"receipt.json",dict(definition=sha_file(lock),seeds=sorted([42,*seeds]),rows=len(combined),
         additional_updates=3840*len(seeds),
         models={folder(f,a,m,s).name:sha_file(folder(f,a,m,s)/"receipt.json")
                 for s in seeds for f in range(len(FOLDS)) for a in DESIGNS for m in MODES},
         products={p.name:sha_file(p) for p in target.glob("*.csv*")}))
    print(out.query('rate==0 and checkpoint==320 and metric=="mse"')
          [["seed","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
