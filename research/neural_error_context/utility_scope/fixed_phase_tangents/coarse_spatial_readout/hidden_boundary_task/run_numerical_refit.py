"""Test registered numerical and matched-medium source coverage for fine residual readouts."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boundary_data import HALF, load_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from generator import draw
from hidden_resolution import ResolutionReadout, detailed
from innovation_assay import long_rows, measures
from issue_boundary import prepare
from matched_training import fit_model
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE


HERE=Path(__file__).resolve().parent
OUT=HERE/"numerical_refit"
SOURCE=HERE/"numerical_source"
TRANSFER=HERE/"numerical_transfer"
PLANS={"numerical_coarse":("numeric","coarse"),"numerical_detail":("numeric","detail"),
       "mixed_coarse":("mixed","coarse"),"mixed_detail":("mixed","detail")}


def numeric_features(record,j):
    fields=dict(observed=record["x"],native=record["b"],history=record["h"],hidden=record["hidden"],
                rate=torch.tensor([p["rate"] for p in record["rows"]]))
    return detailed(prepare(fields,HALF/str(j)/"auxiliary"/"outer"))


def join(m,n):
    mq,a,s=m
    nq,b,t=n
    return {k:torch.cat((mq[k],nq[k])) for k in mq},torch.cat((a,b)),torch.cat((s,t))


def metrics(p,y,anchor,scope,fold,steps):
    ref=anchor["reference"]
    mask=torch.ones_like(y[:,:1])
    meta=pd.DataFrame(p["rows"]).assign(panel=scope)
    values=[]
    for step,all_ in steps.items():
        for k,z in {**anchor,**all_}.items():
            stat=measures(y,z,mask,ref,z-ref)
            values.append(long_rows(meta,42,scope,k,stat).assign(checkpoint=step,fold=fold))
    return pd.concat(values,ignore_index=True)


def statistics(raw):
    f=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    keys=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
    output=[]
    for (scope,step),table in f.groupby(["scope","checkpoint"]):
        actual=files(table,["arm"],keys)
        for k in keys:
            m=actual[k].unstack("arm")
            for a in PLANS:
                for b in [*PLANS,"reference","native","simple_refit","history","measured_only_transfer"]:
                    if b!=a and b in m:
                        output.append(dict(scope=scope,checkpoint=step,metric=k,arm=a,reference=b,**boot(m[[a,b]],gain)))
    return pd.DataFrame(output)


def run():
    setup()
    torch.set_num_threads(4)
    train_receipt=trusted(SOURCE,"files.csv")
    assert train_receipt["protocol"]==filestamp(HERE/"NUMERICAL_REFIT_PROTOCOL.md")
    evaluation=trusted(TRANSFER,"registration.csv")
    packet_name=CACHE/evaluation["packet_file"]
    target_name=CACHE/evaluation["targets_file"]
    assert filestamp(packet_name)==evaluation["packet_sha256"] and filestamp(target_name)==evaluation["targets_sha256"]
    frozen=torch.load(packet_name,map_location="cpu",weights_only=True)
    registry=pd.read_csv(SOURCE/"files.csv")
    out=[]
    for row in registry.itertuples(index=False):
        j=int(row.fold)
        path=CACHE/row.file
        label_path=CACHE/row.targets
        assert filestamp(path)==row.data and filestamp(label_path)==row.label_sha256
        source=torch.load(path,map_location="cpu",weights_only=True)
        measured,binding=load_fold(j)
        m,y,_=measured["fitting"]
        truth=torch.load(label_path,map_location="cpu",weights_only=True)
        if not set(ast.literal_eval(row.source_groups)).issubset(set(x["group"] for x in m["rows"])):
            raise ValueError("Numerical and measured fitting group registers diverge")
        measured_design=detailed(measured["fitting"])
        measured_held=detailed(measured["held"])
        numeric_design=numeric_features(source,j)
        combined=join(measured_design,numeric_design)
        target=torch.cat((y,truth)).cuda()
        observations=len(y)
        num_draw=draw(pd.DataFrame(source["rows"]),384,42)
        piv_draw=draw(pd.DataFrame(m["rows"]),384,42)
        draws={"numeric":[q+observations for q in num_draw],
               "mixed":[np.r_[a[:2],b[:2]+observations] for a,b in zip(piv_draw,num_draw)]}
        anchor=OUT/str(j)
        all_fields={}
        fitted={}
        for key,(medium,resolution) in PLANS.items():
            result,_=fit_model(ResolutionReadout,resolution,"aligned",combined,measured_held,target,draws[medium],anchor/key,42)
            fitted[key]=result
        for name,val in frozen.items():
            fold,scope=name.split("/")
            if int(fold)!=j:
                continue
            p={**val,"hidden":val["direct"]}
            all_fields[scope]=(p,numeric_features(p,j))
        points={"measured_original":(measured["held"][0],{step:{k:v[step] for k,v in fitted.items()} for step in (128,384)})}
        for scope,(val,features) in all_fields.items():
            q,a,s=features
            runs={k:{} for k in (128,384)}
            for key,(_,kind) in PLANS.items():
                snapshot=ResolutionReadout().cuda().eval()
                for step in (128,384):
                    f=anchor/key/f"step{step}.pt"
                    trusted(f.parent,f.name)
                    snapshot.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
                    with torch.no_grad():
                        runs[step][key]=torch.cat([snapshot(z,b,c,kind)[0].cpu()
                                                   for z,b,c in zip(q["aligned"].split(12),a.split(12),s.split(12))])
            points[scope]=(val,runs)
        file=CACHE/f"boundary-numeric-refit-issued-{j}.pt"
        torch.save({scope:q for scope,(_,q) in points.items()},file)
        scored=torch.load(target_name,map_location="cpu",weights_only=True)
        for scope,(val,runs) in points.items():
            physical=measured["held"][1] if scope=="measured_original" else scored[f"{j}/{scope}"]
            refs={**val.get("refs",{}),"reference":val["hidden"],"native":val["b"],"history":val["h"]}
            out.append(metrics(val,physical,refs,scope,j,runs))
        pd.DataFrame(draws["mixed"]).to_csv(anchor/"mixed_order.csv",index=False,header=False)
        pd.DataFrame(draws["numeric"]).to_csv(anchor/"numeric_order.csv",index=False,header=False)
        save(anchor,fold=j,source_windows_numerical=len(truth),source_windows_measured=len(y),
             data=row.data,forecast_issue=filestamp(file),forecast_cache=file.name)
        print("Detailed numerical source fit",j,flush=True)
    data=pd.concat(out,ignore_index=True)
    prior=trusted(TRANSFER/"scores","physical_leads.csv.gz")
    a=pd.read_csv(TRANSFER/"scores"/"physical_leads.csv.gz",low_memory=False)
    earlier=a.query('seed==42 and arm=="direct_detail_signed"')
    data=pd.concat([data,*[earlier.assign(arm="measured_only_transfer",checkpoint=k) for k in (128,384)]],ignore_index=True)
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    test=statistics(data)
    test.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"NUMERICAL_REFIT_PROTOCOL.md"),
         numerical_source=filestamp(SOURCE/"receipt.json"),fixed_transfer=prior["freeze"],
         updates=3*len(PLANS)*384,models=3*len(PLANS),new_native_denoises=0,new_confirmation_opened=0)
    print(test.query('checkpoint==384 and metric=="mse" and reference in ["reference","numerical_coarse","mixed_coarse"]')[["scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
