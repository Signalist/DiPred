"""Test signed cross-lead denoising relations on cached one-trajectory outputs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from denoise_relation import DenoiseRelationReadout, WIRING, relation_inputs
from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from matched_training import STEPS, fit_model, forecast
from plot_gradient_probe import render
from run_band_fit import BAND
from run_gradient_probe import CACHE, TRANSFER, archive, point_scores
from run_numerical_refit import join
from run_temporal import ANCHOR_NAME, OUT as TEMPORAL, anchor_packet, numerical_support
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from temporal_state import temporal_features

WORK=HERE/"relation_runs"
CAPTURE=HERE.parents[2]/"material_innovation"/"vorticity_balance"/"native_hidden_crosslead"/"captured"
ARCHIVE=Path("/tmp/dipred-controlled-transfer-v1")


class CleanArchive:
    def __init__(self):
        note=trusted(CAPTURE,"prediction_parity.csv")
        file=ARCHIVE/note["cache"]
        assert filestamp(file)==note["cache_sha256"] and not note["train_labels_stored"]
        assert note["identity"]["stages"]==[99,66,33,0]
        bank=torch.load(file,map_location="cpu",weights_only=True)
        self.locations={key:i for i,key in enumerate(bank["identities"])}
        assert len(self.locations)==note["unique_windows"]
        self.clean=bank["clean"]
        self.capture=filestamp(CAPTURE/"receipt.json")
        self.identity=note["cache_sha256"]
        self.native=note["identity"]["native_weight_sha256"]

    def read(self, frames):
        query=frames["x"].cpu().float().contiguous().numpy()
        digests=[hashlib.sha256(value.tobytes()).hexdigest() for value in query]
        if any(x not in self.locations for x in digests):
            raise ValueError("A registered observation is missing its capture")
        return self.clean[[self.locations[x] for x in digests]],digests


def make_record(fields, aux, anchor, capture):
    base=temporal_features(fields,aux,anchor,build_control=False)
    clean,digests=capture.read(fields)
    ready,precision=relation_inputs(base,clean,fields)
    info=pd.DataFrame(fields["rows"])[["file","group","rate","boundary"]].assign(
        observed_sha256=digests,native_rms_difference=precision.numpy())
    return ready,info


def load_model(weight):
    trusted(weight.parent,weight.name)
    m=DenoiseRelationReadout().cuda().eval()
    m.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return m


def fit(fold,seed,capture):
    m,n,ny,h,identity=registered_inputs(fold)
    frozen,proof=anchor_packet(fold,identity)
    current,my,aux=m["fitting"]
    source,fit_m=make_record(current,aux,frozen["fitting"][:len(my)],capture)
    more,fit_n=make_record(n,numerical_support(n,fold),frozen["fitting"][len(my):],capture)
    fitting=join(source,more)
    del source,more
    cases,_,aux_test=m["held"]
    assessment,ver=make_record(cases,aux_test,frozen["held"]["measured_original"],capture)
    candidate={"measured_original":assessment}
    register=[fit_m.assign(scope="source_measured"),fit_n.assign(scope="source_numerical"),
              ver.assign(scope="measured_original")]
    for scope,q in h.items():
        design,parity=make_record(q,numerical_support(q,fold),frozen["held"][scope],capture)
        candidate[scope]=design
        register.append(parity.assign(scope=scope))
    declared=WORK/str(seed)/str(fold)
    declared.mkdir(exist_ok=True,parents=True)
    recorded=pd.concat(register,ignore_index=True)
    own=set(recorded.loc[recorded.scope.str.startswith("source_"),"observed_sha256"])
    external=set(recorded.loc[~recorded.scope.str.startswith("source_"),"observed_sha256"])
    assert own.isdisjoint(external)
    recorded.to_csv(declared/"stage_parity.csv",index=False)
    a=BAND/str(seed)/str(fold)
    prior=trusted(a,"mixed_order.csv")
    order=pd.read_csv(a/"mixed_order.csv",header=None).to_numpy()
    forecasts={k:{ANCHOR_NAME:{step:v[1].cpu() for step in STEPS}} for k,v in candidate.items()}
    target=torch.cat((my,ny)).cuda()
    for arm in WIRING:
        issued,_=fit_model(DenoiseRelationReadout,"attention",arm,fitting,assessment,target,order,declared/arm,seed)
        forecasts["measured_original"][arm]=issued
        for view,ready in candidate.items():
            if view!="measured_original":
                forecasts[view][arm]={step:forecast(load_model(declared/arm/f"step{step}.pt"),ready,"attention",arm)
                                      for step in STEPS}
        print("Cached-stage relations",seed,fold,arm,flush=True)
    out=CACHE/f"frozen-fine-stage-relation-{seed}-{fold}.pt"
    torch.save(forecasts,out)
    receipt=dict(fold=fold,package=out.name,package_sha256=filestamp(out))
    save(declared,**receipt,code=filestamp(__file__),architecture=filestamp(HERE/"denoise_relation.py"),
         protocol=filestamp(HERE/"DENOISE_RELATION_PROTOCOL.md"),seed=seed,
         original_capture=capture.capture,original_archive=capture.identity,native_weight=capture.native,
         anchor_archive=proof["cache_sha256"],fold_draws=prior["products"]["mixed_order.csv"],
         checked_stage_rms_damage=float(recorded.native_rms_difference.max()),
         new_native_denoises=0,new_confirmation_opened=0)
    return receipt


def score(registration,seed):
    note=trusted(TRANSFER,"registration.csv")
    y=torch.load(archive(note,"targets_file","targets_sha256"),map_location="cpu",weights_only=True)
    all_rows=[]
    for record in registration:
        j=record["fold"]
        forecasts=torch.load(archive(record,"package","package_sha256"),map_location="cpu",weights_only=True)
        measured,_,_,num,_=registered_inputs(j)
        for scope,points in forecasts.items():
            if scope=="measured_original":
                fields,truth,_=measured["held"]
            else:
                fields,truth=num[scope],y[f"{j}/{scope}"]
            for step,a in points[ANCHOR_NAME].items():
                f={k:v[step] for k,v in points.items()}
                all_rows.append(point_scores(fields,truth,a,f,scope,j).assign(checkpoint=step,seed=seed))
    reference=TEMPORAL/str(seed)
    stamp=trusted(reference,"physical_leads.csv.gz")
    archive_table=pd.read_csv(reference/"physical_leads.csv.gz",low_memory=False).query(
        'arm in ["native","convolution","state_one","cartesian_signed","reference","simple_refit","history"]')
    return pd.concat([*all_rows,archive_table],ignore_index=True),stamp["products"]["physical_leads.csv.gz"]


def summarize(rows):
    full=rows.assign(first=rows.mse.where(rows.lead.eq(1)),early5=rows.mse.where(rows.lead.le(5)),
                     late5=rows.mse.where(rows.lead.ge(16)))
    paired,absolute=[],[]
    for (scope,step),group in full.groupby(["scope","checkpoint"]):
        for seed,p in [(0,group),*((k,g) for k,g in group.groupby("seed"))]:
            result=files(p,["arm"],[*METRICS,"energy","alignment","utility"])
            absolute.append(result.groupby("arm").mean().reset_index().assign(scope=scope,checkpoint=step,seed=seed))
            for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
                z=result[metric].unstack("arm")
                for mode in WIRING:
                    for other in (*WIRING,ANCHOR_NAME,"convolution","cartesian_signed"):
                        if mode!=other:
                            paired.append(dict(scope=scope,checkpoint=step,metric=metric,arm=mode,reference=other,
                                               seed=seed,**boot(z[[mode,other]],gain)))
    return pd.DataFrame(paired),pd.concat(absolute,ignore_index=True)


def finalize(root,rows,**extra):
    paired,absolute=summarize(rows)
    root.mkdir(exist_ok=True)
    paired.to_csv(root/"paired.csv",index=False)
    absolute.to_csv(root/"absolute.csv",index=False)
    rows.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(root,code=filestamp(__file__),protocol=filestamp(HERE/"DENOISE_RELATION_PROTOCOL.md"),
         new_native_denoises=0,new_confirmation_opened=0,**extra)
    labels={"native":("Native","#888786"),ANCHOR_NAME:("Frozen fine forecast","#252627"),
            "convolution":("Temporal convolution","#6b84a6"),"signed_stages":("Signed stage relation","#d34932"),
            "unsigned_stages":("Unsigned stage relation","#8162aa"),"physical_relation":("Issued-field relation","#338e77")}
    render(root,root/"figures",labels,384)
    print(paired.query('seed==0 and checkpoint==384 and metric=="mse" and arm=="signed_stages"')[
        ["scope","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def run(seed):
    capture=CleanArchive()
    data,reference=score([fit(j,seed,capture) for j in (0,1,2)],seed)
    finalize(WORK/str(seed),data,seed=seed,reference=reference,stage_capture=capture.capture,
             updates=3*len(WIRING)*384)


def combine(seeds):
    paths=[WORK/str(k) for k in seeds]
    note=[trusted(p,"physical_leads.csv.gz") for p in paths]
    data=pd.concat([pd.read_csv(p/"physical_leads.csv.gz",low_memory=False) for p in paths],ignore_index=True)
    finalize(WORK/"replication",data,seeds=seeds,sources=[f["products"]["physical_leads.csv.gz"] for f in note])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--combine",type=int,nargs="+")
    args=cli.parse_args()
    setup()
    torch.set_num_threads(4)
    if args.combine:
        combine(args.combine)
    else:
        run(args.seed)
