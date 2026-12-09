"""Change only group-held source anchor strength; preserve actual outer evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fresh_state import lawful_features
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE, NESTED, OUT as HALF, SEED, STEPS, draw, packet, score, train_model


HERE=Path(__file__).resolve().parent
LICENSED=HERE/"source_issues"
OUT=HERE/"refits"
ARMS=("parallel_raw","parallel_motion","parallel_fresh","recurrent_fresh")


def summary(data):
    measured=data.query('role=="held"')
    q=measured.assign(first=measured.mse.where(measured.lead.eq(1)),early5=measured.mse.where(measured.lead.le(5)),
                      late5=measured.mse.where(measured.lead.ge(16)))
    metrics=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    results=[]
    for step, part in q.groupby("checkpoint"):
        formal=files(part,["arm"],metrics)
        for metric in metrics:
            matrix=formal[metric].unstack("arm")
            for k in ARMS:
                opposite=["published_hidden",f"half_{k}"]
                if k!="parallel_raw":
                    opposite.append("parallel_raw")
                if k=="recurrent_fresh":
                    opposite.append("parallel_fresh")
                for ref in opposite:
                    results.append(dict(step=step,metric=metric,arm=k,reference=ref,**boot(matrix[[k,ref]],gain)))
    return pd.DataFrame(results)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",type=int,choices=(0,1,2))
    selected=cli.parse_args().fold
    setup()
    torch.set_num_threads(4)
    provenance=trusted(LICENSED,"source_risks.csv") if selected is None else None
    primary=trusted(HALF,"physical_leads.csv.gz")
    if provenance is not None:
        assert provenance["half"]==primary["nested"]
    archive=pd.read_csv(HALF/"physical_leads.csv.gz",low_memory=False).query('role=="held"')
    rows=[]
    for j in (0,1,2) if selected is None else (selected,):
        old=json.loads((NESTED/str(j)/"receipt.json").read_text())
        new=trusted(LICENSED/str(j),"source_risks.csv")
        assert filestamp(NESTED/str(j)/"receipt.json")==new["half_ref"]
        f0=trusted(HALF/str(j),"leads.csv.gz")
        tensor,labels,auxiliary,new_anchors=(CACHE/q for q in (old["predictors"],old["label_archive"],
                                                             f0["auxiliary_issue"],new["new_reference"]))
        expected=(old["predictors_sha256"],old["label_sha256"],f0["auxiliary_sha256"],new["new_reference_sha256"])
        assert tuple(map(filestamp,(tensor,labels,auxiliary,new_anchors)))==expected
        result_folder=OUT/str(j)
        if (result_folder/"receipt.json").is_file():
            local=trusted(result_folder,"leads.csv.gz")
            assert local["reference_binding"]==list(expected) and local["code"]==filestamp(__file__)
            rows.append(pd.read_csv(result_folder/"leads.csv.gz",low_memory=False))
            continue
        past=torch.load(tensor,map_location="cpu",weights_only=True)
        target=torch.load(labels,map_location="cpu",weights_only=True)
        aux=torch.load(auxiliary,map_location="cpu",weights_only=True)
        anchor=torch.load(new_anchors,map_location="cpu",weights_only=True)
        assert anchor.shape==past["fitting"]["hidden"].shape
        s={**past["fitting"],"hidden":anchor}
        h=past["held"]
        a,b=packet(s,target["fitting"]),packet(h,target["held"])
        training=lawful_features(s,aux["fitting"])
        evaluation=lawful_features(h,aux["held"])
        sequence=draw(a.meta,STEPS[-1],SEED)
        order=pd.read_csv(HALF/str(j)/"draws.csv",header=None).to_numpy()
        np.testing.assert_array_equal(sequence,order)
        kcorr={k:train_model(training,evaluation,a.target.cuda(),k,sequence,OUT/str(j)/k) for k in ARMS}
        statements=[]
        for k in STEPS:
            predictions={name:d[k] for name,(d,_) in kcorr.items()}
            statements.append(score(b,{"published_hidden":b.anchor,**predictions},"held",k,j))
        issued={name:v for name,(_,v) in kcorr.items()}
        statements.append(score(a,{"near_full_anchor":a.anchor,**issued},"fitting",STEPS[-1],j))
        information=pd.concat(statements,ignore_index=True)
        information.to_csv(OUT/str(j)/"leads.csv.gz",index=False,compression=GZIP)
        save(OUT/str(j),fold=j,source_changes=new["new_reference_sha256"],unchanged_auxiliary=f0["auxiliary_sha256"],
             unchanged_held_reference=old["held_release"],source_windows=len(a.obs),held_windows=len(b.obs),
             reference_binding=list(expected),code=filestamp(__file__))
        rows.append(information)
        print("Near-full matched correction fold",j,len(a.obs),len(b.obs),flush=True)
    if selected is not None:
        return
    joined=pd.concat(rows,ignore_index=True)
    old_controls=archive[archive.arm.isin(ARMS)].copy()
    old_controls["arm"]="half_"+old_controls.arm
    official=archive.query('arm in ["native","simple_refit","frozen_strong","ordinary_ridge"]')
    result=pd.concat([joined,old_controls,official],ignore_index=True)
    contrasts=summary(result)
    result.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    contrasts.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),reference=filestamp(LICENSED/"receipt.json"),
         previous=filestamp(HALF/"receipt.json"),updates=3*len(ARMS)*STEPS[-1],
         new_native_denoises=0,new_confirmation_opened=0)
    print(contrasts.query('step==384 and metric=="mse"')[["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
