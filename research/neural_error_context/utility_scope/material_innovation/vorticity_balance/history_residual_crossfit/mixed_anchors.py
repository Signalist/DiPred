"""Test matched multi-anchor training at a fixed forecast-time anchor."""
import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from crossfit_readout import LOCK, ROOT, STEPS, fit, query_inputs, readout, score_rows, source_panel
from episode_data import Support
from leave_file import OUT as LEAVE, SPEC, path
from ridge_data import FOLDS
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"mixed"
SEED=42
MODES=("native","zero")
DESIGNS=("cross_and_seen","seen_and_outer")
PAIRS=(
    ("cross_and_seen_native","cross_and_seen_zero"),
    ("seen_and_outer_native","seen_and_outer_zero"),
    ("cross_and_seen_native","seen_and_outer_native"),
    ("cross_and_seen_zero","seen_and_outer_zero"),
    ("cross_and_seen_native","crossfit_native"),
    ("cross_and_seen_native","matched_seen_native"),
    ("cross_and_seen_native","frozen_history"),
    ("seen_and_outer_native","frozen_history"),
    ("cross_and_seen_native","ordinary_ridge"),
)


def mixing_schedule(num):
    old=schedule(list(range(num)),SEED)
    new=[[i+(num if (j+k)%2 else 0) for k,i in enumerate(batch)] for j,batch in enumerate(old)]
    assert all([x%num for x in y]==o for y,o in zip(new,old))
    assert all(sum(x>=num for x in row)==4 for row in new)
    return new


def mixed_inputs(batch, seen, other, k, v, mode):
    a=query_inputs(batch,seen,k,v,mode)
    b=query_inputs(batch,other,k,v,mode)
    assert all(x.shape==y.shape for x,y in zip(a,b))
    data=(torch.cat((x,y)) for x,y in zip(a,b))
    return tuple(data),torch.cat((seen,other)),torch.cat((batch.target,batch.target))


def folder(fold, arm, mode):
    return OUT/f"fold{fold}_{arm}_{mode}"


def operate(panel,fold):
    a,b,history,(k,v),(held_keys,held_values)=panel
    seen=history["matched_seen"]
    contrasting={"cross_and_seen":history["crossfit"],"seen_and_outer":a.anchor}
    order=mixing_schedule(len(a.rows))
    for arm,h in contrasting.items():
        for mode in MODES:
            z,center,y=mixed_inputs(a,seen,h,k,v,mode)
            fit(z,center,y,order,folder(fold,arm,mode),SEED)
            print(fold,arm,mode,"fit",flush=True)
    all_rows=[]
    for step in STEPS:
        predictions={}
        for mode in MODES:
            q=query_inputs(b,b.anchor,held_keys,held_values,mode)
            for arm in DESIGNS:
                name=f"{arm}_{mode}"
                predictions[name]=readout(q,b.anchor,folder(fold,arm,mode),step)
            for old in ("crossfit","matched_seen"):
                predictions[f"{old}_{mode}"]=readout(q,b.anchor,path(fold,old,mode),step)
        predictions.update({k:v.cpu() for k,v in b.competitors.items()})
        predictions.update(frozen_history=b.anchor.cpu(),native=b.native.cpu())
        all_rows.extend(score_rows(b,predictions,SEED,step))
    return all_rows


def summary(raw):
    result=[]
    for rate,panel in ((0,raw),*raw.groupby("rate")):
        for step,data in panel.groupby("checkpoint"):
            for metric in METRICS:
                all_arms=data.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(all_arms)==16
                for arm,ref in PAIRS:
                    result.append(dict(rate=rate,checkpoint=step,metric=metric,arm=arm,reference=ref,
                                        **boot(all_arms[[arm,ref]],gain)))
    return pd.DataFrame(result)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    model_record=LEAVE/"anchor_issue.json"
    proof=read_json(model_record)
    loc=CACHE/f"dipred-file-omission-{sha_file(SPEC)[:19]}.pt"
    assert proof["mapping"]==sha_file(SPEC) and proof["tensor"]==sha_file(loc)
    anchors=torch.load(loc,map_location="cpu",weights_only=False)
    purpose=OUT/"definition.json"
    record=dict(code=sha_file(__file__),lock=sha_file(LOCK),anchor_issue=sha_file(model_record),
                protocol=sha_file(ROOT/"MIXED_ANCHORS.md"),seed=SEED,variants=list(DESIGNS),new_denoises=0)
    if purpose.exists():
        assert read_json(purpose)==record
    else:
        write(purpose,record)
    blob,y,frozen=binding()
    helper=Support()
    leads=[]
    for f in range(len(FOLDS)):
        leads.extend(operate(source_panel(blob,y,frozen,anchors,helper,f),f))
    raw=pd.DataFrame(leads)
    key=["file","origin","rate","arm","checkpoint"]
    assert not raw.duplicated([*key,"lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    out=summary(raw)
    out.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(purpose),rows=len(raw),updates=3840,
           models={folder(f,a,m).name:sha_file(folder(f,a,m)/"receipt.json")
                   for f in range(len(FOLDS)) for a in DESIGNS for m in MODES},
           products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))
    print(out.query('rate==0 and checkpoint==320 and metric=="mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
