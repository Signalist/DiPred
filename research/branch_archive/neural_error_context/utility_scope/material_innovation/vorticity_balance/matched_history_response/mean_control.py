"""Compare the point-field mean against an independently fitted history mean."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import load_tangents
from episode_data import Support
from issue_history_response import ROOT, load_responses
from learn_response import CHECKPOINTS, design, scalar
from load_signal import measured_fold, source_provenance
from observed_attention import rows as physical_rows
from point_decompose import OUT as ORIGINAL, SEEDS, fit, score_at
from response_geometry import fields
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"matched_mean"
LOCK=OUT/"definition.json"
ARMS=("point_mean","history_mean","source_point_mean","source_history_mean","fixed_history")


def mean_direction(v):
    return v.mean(3,keepdim=True).expand_as(v).contiguous()


def summary(raw):
    result=[]
    for (rate,step),x in pd.concat((raw,raw.assign(rate=0))).groupby(["rate","checkpoint"]):
        for seed,q in ((0,x),*x.groupby("seed")):
            for metric in METRICS:
                b=q.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(b)==16
                for ref in ARMS[1:]:
                    result.append(dict(rate=rate,checkpoint=step,seed=seed,metric=metric,arm="point_mean",
                                       reference=ref,**boot(b[["point_mean",ref]],gain)))
    out=pd.DataFrame(result)
    out.to_csv(OUT/"paired.csv",index=False)
    print(out.query('rate==0 and checkpoint==320 and seed==0 and metric in ["mse","mean_field","dynamic"]')
          [["metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    original=ORIGINAL/"receipt.json"
    proof=dict(code=sha_file(__file__),source=source_provenance(),protocol=sha_file(ROOT/"MEAN_CONTROL.md"),
               point_train=sha_file(original),seeds=list(SEEDS),steps=list(CHECKPOINTS))
    if LOCK.exists():
        assert read_json(LOCK)==proof
    else:
        write(LOCK,proof)
    blob,y,previous=binding()
    h,t=load_responses(),load_tangents()
    helper=Support()
    first=read_json(original)
    raw=[]
    for fold,group in enumerate(FOLDS):
        ids=fold_arrays(blob["rows"],group)
        source,held=[measured_fold(blob,y,previous,fold,42,True,k) for k in ("fit","held")]
        choices=[]
        for q,index in zip((source,held),ids):
            specs={k:h[k][index].cuda() for k in ("strong_history","upstream_history")}
            bank=fields(q,t["fields"]["aligned"][index].cuda(),specs)
            choices.append(design(q,bank,helper))
        source_inputs,held_inputs=choices
        compare={k:scalar(mean_direction(source_inputs[k][1]),source).float().reshape(1,2,1,1,1,1)
                 for k in ("point_response","zero_native")}
        refs=dict(fixed_history=held.anchor.cpu(),
                  source_point_mean=(held.anchor+(mean_direction(held_inputs["point_response"][1])*compare["point_response"]).sum(1)).cpu(),
                  source_history_mean=(held.anchor+(mean_direction(held_inputs["zero_native"][1])*compare["zero_native"]).sum(1)).cpu())
        for seed in SEEDS:
            folder=OUT/f"{fold}_{seed}_history_mean"
            original_folder=ORIGINAL/f"{fold}_{seed}_point_mean"
            assert sha_file(original_folder/"receipt.json")==first["fits"][original_folder.name]
            order=schedule(list(range(len(source.rows))),seed)
            fit(*source_inputs["zero_native"],source,order,folder,"point_mean",seed)
            for step in CHECKPOINTS:
                point=score_at(*held_inputs["point_response"],original_folder,"point_mean",step)
                historical=score_at(*held_inputs["zero_native"],folder,"point_mean",step)
                refs.update(point_mean=(held.anchor+point).cpu(),history_mean=(held.anchor+historical).cpu())
                raw.extend(physical_rows(held,refs,seed,step))
        print("mean fold",fold,"complete",flush=True)
    data=pd.DataFrame(raw)
    group=["file","rate","origin","checkpoint","seed","arm"]
    assert not data.duplicated([*group,"lead"]).any() and data.groupby(group).lead.nunique().eq(20).all()
    data=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),late5=data.mse.where(data.lead.ge(16)))
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    summary(data)
    write(OUT/"receipt.json",dict(binding=sha_file(LOCK),rows=len(data),models=len(FOLDS)*len(SEEDS),
          updates=len(FOLDS)*len(SEEDS)*CHECKPOINTS[-1],new_native_denoises=0,
          fits={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")},
          products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
