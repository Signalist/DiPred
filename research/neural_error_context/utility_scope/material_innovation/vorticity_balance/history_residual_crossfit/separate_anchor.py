"""Factor training-history availability between the features and MSE center."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crossfit_readout import LOCK, ROOT, STEPS, fit, folder, query_inputs, readout, score_rows, source_panel
from episode_data import Support
from nested_history import ISSUE, already_issued
from ridge_data import FOLDS
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"separated"
VARIANTS={
    "both_seen":("matched_seen","matched_seen"),
    "both_cross":("crossfit","crossfit"),
    "query_cross":("crossfit","matched_seen"),
    "target_cross":("matched_seen","crossfit"),
}
MODES=("native","zero")
CONTRASTS=(
    ("target_cross","both_seen"), ("both_cross","query_cross"),
    ("query_cross","both_seen"), ("both_cross","target_cross"),
)
LABELS=("mse","after","twice_alignment","energy","gain")
SEED=42


def checkpoint(spec, mode, fold):
    if spec=="both_seen":
        return folder(SEED,fold,f"matched_{mode}")
    if spec=="both_cross":
        return folder(SEED,fold,f"crossfit_{mode}")
    return OUT/f"fold{fold}_{spec}_{mode}"


@torch.no_grad()
def attribution(batch, forecast, name, step, fold):
    e=(batch.target-batch.anchor).double()
    d=forecast.to(e).double()-batch.anchor.double()
    rows=[]
    for tag in ("full","dynamic"):
        err=e if tag=="full" else e-e.mean(2,keepdim=True)
        delta=d if tag=="full" else d-d.mean(2,keepdim=True)
        red=(1,2,3,4)
        base=err.square().mean(red)
        after=(err-delta).square().mean(red)
        dot=2*(err*delta).mean(red)
        energy=delta.square().mean(red)
        torch.testing.assert_close(base-after,dot-energy,rtol=0,atol=1e-12)
        data=torch.stack((base,after,dot,energy,base-after),1).cpu().tolist()
        for row,terms in zip(batch.rows,data):
            rows.append(dict(arm=name,scope=tag,step=step,fold=fold,file=row["file"],group=row["group"],
                             rate=row["rate"],origin=row["origin"],**dict(zip(LABELS,terms))))
    return rows


def work(entered, fold):
    a,b,history,(ak,av),(bk,bv)=entered
    order=schedule(list(range(len(a.rows))),SEED)
    for spec,(keys,targets) in VARIANTS.items():
        if keys==targets:
            continue
        for mode in MODES:
            train=query_inputs(a,history[keys],ak,av,mode)
            fit(train,history[targets],a.target,order,checkpoint(spec,mode,fold),SEED)
            print(fold,spec,mode,"fit",flush=True)
    all_leads,axes=[],[]
    projected={mode:query_inputs(b,b.anchor,bk,bv,mode) for mode in MODES}
    for step in STEPS:
        forecasts={}
        for spec in VARIANTS:
            for mode in MODES:
                label=f"{spec}_{mode}"
                p=readout(projected[mode],b.anchor,checkpoint(spec,mode,fold),step)
                forecasts[label]=p
                axes.extend(attribution(b,p,label,step,fold))
        forecasts["frozen_history"]=b.anchor.cpu()
        all_leads.extend(score_rows(b,forecasts,SEED,step))
    return all_leads,axes


def summarize(frame):
    out=[]
    for rate,rows in ((0,frame),*frame.groupby("rate")):
        for step,full in rows.groupby("checkpoint"):
            for metric in METRICS:
                wide=full.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(wide)==16
                for mode in MODES:
                    pairs=[(f"{a}_{mode}",f"{b}_{mode}") for a,b in CONTRASTS]
                    pairs+=[(f"{x}_{mode}","frozen_history") for x in VARIANTS]
                    for arm,ref in pairs:
                        out.append(dict(rate=rate,checkpoint=step,metric=metric,arm=arm,reference=ref,
                                        **boot(wide[[arm,ref]],gain)))
                for spec in VARIANTS:
                    a,b=f"{spec}_native",f"{spec}_zero"
                    out.append(dict(rate=rate,checkpoint=step,metric=metric,arm=a,reference=b,
                                    **boot(wide[[a,b]],gain)))
    return pd.DataFrame(out)


def main():
    configure()
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    helper=Support()
    OUT.mkdir(exist_ok=True)
    setting=OUT/"definition.json"
    record=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"FACTORIAL.md"),crossfit_lock=sha_file(LOCK),
                issued=sha_file(ISSUE),variants={k:list(v) for k,v in VARIANTS.items()},seed=SEED,native_calls=0)
    if setting.exists():
        assert read_json(setting)==record
    else:
        write(setting,record)
    anchors=already_issued()
    leads,axis=[],[]
    for fold in range(len(FOLDS)):
        l,d=work(source_panel(blob,y,frozen,anchors,helper,fold),fold)
        leads.extend(l)
        axis.extend(d)
    raw=pd.DataFrame(leads)
    key=["file","origin","rate","checkpoint","arm"]
    assert not raw.duplicated([*key,"lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    scored=summarize(raw)
    scored.to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(axis).to_csv(OUT/"direction_windows.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(setting),rows=len(raw),direction_rows=len(axis),
         weights={checkpoint(spec,mode,f).name:sha_file(checkpoint(spec,mode,f)/"receipt.json")
                  for spec in VARIANTS for mode in MODES for f in range(len(FOLDS))},
         products={v.name:sha_file(v) for v in OUT.glob("*.csv*")}))
    print(scored.query('rate==0 and checkpoint==320 and metric=="mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
