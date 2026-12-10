"""Test phase angle learning without constraining the direction to the native donor."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_phase_residual import LOCK as PRIMARY,OUT as MODELS,ROOT,STEPS,gathered,inference,load_inputs,train
from fit_smoother import pattern
from observed_attention import rows as measurements
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from spectral_phase_data import load
from train_prefix import configure

OUT=ROOT/"free"
LOCK=OUT/"definition.json"
SEED=42
ARMS={"free_native":"native_phase","free_history":"zero_native","free_radial":"radial"}
REFERENCES=("free_history","free_radial","frozen_base","native_phase","radial","zero_native_total","native","simple_refit",
            "strong_direct","ordinary_ridge","full","strict_full")


@torch.no_grad()
def new_inputs(panels):
    for p in panels.values():
        for arm,existing in ARMS.items():
            q,c,d=p.features[existing]
            s=torch.ones_like(d)
            if existing!="radial":
                s=s.tanh()
            p.features[arm]=(q,c,s)


def summarize(raw):
    res=[]
    common=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))]
    for scope,t,metrics in (("all",raw,METRICS),("shared",common,("mse",))):
        for (domain,rate,step),b in pd.concat((t,t.assign(rate=0))).groupby(["modality","rate","checkpoint"]):
            for metric in metrics:
                v=b.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(v)==16
                for ref in REFERENCES:
                    res.append(dict(domain=domain,rate=rate,scope=scope,checkpoint=step,metric=metric,arm="free_native",
                                    reference=ref,**boot(v[["free_native",ref]],gain)))
    result=pd.DataFrame(res)
    result.to_csv(OUT/"paired.csv",index=False)
    print(result.query('rate==0 and checkpoint==320 and metric in ["mse","dynamic"] and reference in ["free_history","free_radial","frozen_base","native_phase"]')
          [["domain","scope","metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    proof=dict(code=sha_file(__file__),primary=sha_file(PRIMARY),model=sha_file(MODELS/"screen"/"receipt.json"),
               protocol=sha_file(ROOT/"FREE_ANGLE.md"),seed=SEED,steps=list(STEPS),arms=ARMS)
    if LOCK.exists():
        assert read_json(LOCK)==proof
    else:
        write(LOCK,proof)
    panels,_=load()
    load_inputs(panels)
    new_inputs(panels)
    scores,checks=[],[]
    for fold,g in enumerate(FOLDS):
        selection={k:fold_arrays(p.rows,g) for k,p in panels.items()}
        train_ids={k:v[0] for k,v in selection.items()}
        order=pattern(tuple(len(x) for x in train_ids.values()),SEED,"mixed")
        for arm,kind in ARMS.items():
            train(gathered(panels,train_ids,arm),kind,order,OUT/f"{fold}_{arm}",SEED)
        for domain,p in panels.items():
            ix=selection[domain][1]
            fields={k:v[ix] for k,v in p.refs.items()}
            z=p.target[ix].cpu()
            context=SimpleNamespace(rows=[p.rows[i] for i in ix],target=z,mask=torch.ones_like(z[:,0],dtype=torch.bool))
            for step in STEPS:
                for tag in (*ARMS,"native_phase","radial","zero_native"):
                    if tag in ARMS:
                        name=ARMS[tag]
                        folder=OUT/f"{fold}_{tag}"
                    else:
                        name=tag
                        folder=MODELS/"screen"/f"{fold}_{SEED}_{tag}"
                    delta,var,amp=inference(tuple(t[ix] for t in p.features[tag]),folder,step,name)
                    fields[tag]=p.base[ix].cpu()+delta
                    if tag=="zero_native":
                        fields["zero_native_total"]=p.pure[ix].cpu()+delta
                    if tag=="free_history":
                        fields["free_history_total"]=p.pure[ix].cpu()+delta
                    checks.append(dict(domain=domain,fold=fold,arm=tag,checkpoint=step,var=var,max_coefficient_magnitude_change=amp))
                scores.extend(dict(r,modality=domain,boundary=context.rows[j//20%len(ix)]["boundary"])
                              for j,r in enumerate(measurements(context,fields,SEED,step)))
        print("free rotation fold",fold,"scored",flush=True)
    t=pd.DataFrame(scores)
    keys=["modality","file","origin","rate","arm","checkpoint"]
    assert not t.duplicated([*keys,"lead"]).any() and t.groupby(keys).lead.nunique().eq(20).all()
    t=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),late5=t.mse.where(t.lead.ge(16)))
    t.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(checks).to_csv(OUT/"amplitude_audit.csv",index=False)
    summarize(t)
    finished={d.parent.name:sha_file(d) for d in OUT.glob("*/receipt.json")}
    write(OUT/"receipt.json",dict(lock=sha_file(LOCK),rows=len(t),models=len(finished),updates=len(finished)*STEPS[-1],
          new_native_denoises=0,fits=finished,products={k.name:sha_file(k) for k in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
