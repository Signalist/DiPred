"""Strict X-only detail control and matched Native query on the same history reference."""

from pathlib import Path

import pandas as pd
import torch

from boundary_data import load_fold,ordered
from fit_dynamic import setup
from fit_phase import GZIP,save,trusted
from hidden_resolution import ResolutionReadout,detailed
from matched_training import fit_model
from score_innovation_assay import files
from score_phase_tangents import boot,gain
from stage_refinement_fields import filestamp
from train_fresh_state import packet,score


HERE=Path(__file__).resolve().parent
OUT=HERE/"history_refit"
FULL=HERE/"resolution_fit"
MODES=("history_detail","history_plus_native")


def history_view(record,mode):
    f,y,aux=record
    changed={**f,"hidden":f["h"]}
    if mode=="history_detail":
        changed={**changed,"b":f["h"]}
    return changed,y,aux


def run():
    setup()
    torch.set_num_threads(4)
    promoted=trusted(FULL,"physical_leads.csv.gz")
    rows=[]
    for j in (0,1,2):
        cases,id_=load_fold(j)
        source,y,_=cases["fitting"]
        target,t,_=cases["held"]
        view=packet(target,t)
        order=ordered(source,y,j,42)
        folder=OUT/str(j)
        result={}
        for mode in MODES:
            a,b=(detailed(history_view(cases[k],mode)) for k in ("fitting","held"))
            result[mode],_=fit_model(ResolutionReadout,"detail","aligned",a,b,y.cuda(),order,folder/mode,42)
        for step in (128,384):
            issued={k:table[step] for k,table in result.items()}
            rows.append(score(view,{"frozen_history":target["h"],**issued},"held",step,j))
        save(folder,fold=j,data_receipt=id_["reference_binding"],matched_order=True)
        print("Strict history depth",j,len(t),flush=True)
    fresh=pd.concat(rows,ignore_index=True)
    others=pd.read_csv(FULL/"physical_leads.csv.gz",low_memory=False)
    others=others.query('role=="held" and arm in ["published_hidden","detail_signed","native","simple_refit","near_archived_raw","ordinary_ridge"]')
    data=pd.concat((fresh,others),ignore_index=True)
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    annotated=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                          late5=data.mse.where(data.lead.ge(16)))
    names=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
    result=[]
    for k,q in annotated.groupby("checkpoint"):
        visible=files(q,["arm"],names)
        for metric in names:
            x=visible[metric].unstack("arm")
            for a,b in (("detail_signed","history_detail"),("detail_signed","history_plus_native"),
                        ("history_plus_native","history_detail"),("history_detail","frozen_history"),
                        ("detail_signed","published_hidden"),("detail_signed","ordinary_ridge")):
                result.append(dict(step=k,metric=metric,arm=a,reference=b,**boot(x[[a,b]],gain)))
    df=pd.DataFrame(result)
    df.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"HISTORY_PROTOCOL.md"),previous=promoted["origin"],
         updates=3*len(MODES)*384,models=3*len(MODES),new_native_denoises=0,new_confirmation_opened=0)
    print(df.query('step==384 and metric=="mse"')[["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
