"""Fit a strict history-only fine head and an otherwise identical Native-query head."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from band_readout import BandReadout, features
from boundary_data import load_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from matched_training import STEPS, fit_model, forecast
from run_band_fit import BAND
from run_gradient_probe import CACHE, HERE, SOURCE, TRANSFER, archive, point_scores
from run_numerical_refit import join
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

DESTINATION = HERE/"history_query"
VARIANTS = ("history_fine","history_native_fine")
FEATURE = "without_auxiliary"


def legal(fields, native):
    view = {**fields,"hidden":fields["h"]}
    if not native:
        view["b"] = fields["h"]
    h = view["h"]
    empty = dict(whole=torch.zeros_like(h), short=h.new_zeros((len(h),3,2,4,32,64)))
    return features((view,None,empty))


def config(inputs, native):
    expected = {"observed","history","rate"}
    if native:
        expected.add("native")
    if set(inputs)!=expected:
        raise ValueError("Unexpected device forecast inputs")
    x,h,rate = (inputs[k] for k in ("observed","history","rate"))
    b = inputs["native"] if native else h
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or len(x)==0:
        raise ValueError("Unexpected observed axis or frame count")
    for v in (x,h,b):
        if v.shape!=x.shape or v.dtype!=torch.float32 or not torch.isfinite(v).all():
            raise ValueError("Unexpected velocity fields")
    if rate.shape!=(len(x),) or not torch.isin(rate,rate.new_tensor([1,2])).all():
        raise ValueError("Invalid cadence")
    return legal(dict(x=x,h=h,b=b,rows=[dict(rate=int(r)) for r in rate.tolist()]),native)


def model_for(weight):
    trusted(weight.parent,weight.name)
    q = BandReadout().cuda().eval()
    q.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return q


def fit(seed, output):
    setup()
    torch.set_num_threads(4)
    existing=trusted(BAND/str(seed),"physical_leads.csv.gz")
    trusted(SOURCE,"files.csv")
    rows=pd.read_csv(SOURCE/"files.csv")
    note=trusted(TRANSFER,"registration.csv")
    hold=torch.load(archive(note,"packet_file","packet_sha256"),map_location="cpu",weights_only=True)
    labels_path=archive(note,"targets_file","targets_sha256")
    output.mkdir(exist_ok=True,parents=True)
    receipts=[]
    for row in rows.itertuples(index=False):
        j=int(row.fold)
        n=torch.load(archive(row._asdict(),"file","data"),map_location="cpu",weights_only=True)
        nt=torch.load(archive(row._asdict(),"targets","label_sha256"),map_location="cpu",weights_only=True)
        m, binding=load_fold(j)
        src,y,_=m["fitting"]
        pred,_,_=m["held"]
        targets=torch.cat((y,nt)).cuda()
        manifest=BAND/str(seed)/str(j)
        trusted(manifest,"mixed_order.csv")
        draws=pd.read_csv(manifest/"mixed_order.csv",header=None).to_numpy()
        at=output/str(j)
        forecasts={}
        for route in VARIANTS:
            use = route=="history_native_fine"
            source=join(legal(src,use),legal(n,use))
            held=legal(pred,use)
            fitted,_=fit_model(BandReadout,"fine",FEATURE,source,held,targets,draws,at/route,seed)
            forecasts[route]={"measured_original":fitted}
            del source, held
            for ident,p in hold.items():
                fold,name=ident.split("/")
                if int(fold)!=j:
                    continue
                q=legal(p,use)
                forecasts[route][name]={s:forecast(model_for(at/route/f"step{s}.pt"),q,"fine",FEATURE) for s in STEPS}
        dest=CACHE/f"gradient-fine-history-query-{seed}-{j}.pt"
        torch.save(forecasts,dest)
        tape=dict(fold=j,issue=dest.name,issue_sha256=filestamp(dest))
        save(at,**tape,source_measured=len(y),source_numerical=len(nt),
             source_bindings=binding["reference_binding"],training_draws=filestamp(manifest/"mixed_order.csv"))
        receipts.append(tape)
        print("History anchor paired predictions issued",j,flush=True)
    truth=torch.load(labels_path,map_location="cpu",weights_only=True)
    out=[]
    for record in receipts:
        j=record["fold"]
        m,_=load_fold(j)
        obs,y,_=m["held"]
        table=torch.load(archive(record,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        for scope in table[VARIANTS[0]]:
            if scope=="measured_original":
                fields,label=obs,y
            else:
                k=f"{j}/{scope}"
                fields,label=hold[k],truth[k]
            for step in STEPS:
                p={a:pred[scope][step] for a,pred in table.items()}
                out.append(point_scores(fields,label,fields["h"],{"frozen_history":fields["h"],**p},scope,j).assign(checkpoint=step,seed=seed))
    fixed=pd.read_csv(BAND/str(seed)/"physical_leads.csv.gz",low_memory=False).query(
        'arm in ["fine_no_auxiliary","reference","cartesian_signed","native"]')
    records=pd.concat([*out,fixed],ignore_index=True)
    records=records.assign(first=records.mse.where(records.lead.eq(1)),
                           early5=records.mse.where(records.lead.le(5)),late5=records.mse.where(records.lead.ge(16)))
    scoring=[]
    for (scope,step), table in records.groupby(["scope","checkpoint"]):
        risk=files(table,["arm"],METRICS)
        for metric in METRICS[:-1]:
            pivot=risk[metric].unstack("arm")
            for left in VARIANTS:
                for right in ("frozen_history","history_fine","fine_no_auxiliary","reference","cartesian_signed","native"):
                    if left!=right:
                        scoring.append(dict(scope=scope,checkpoint=step,metric=metric,arm=left,reference=right,
                                            **boot(pivot[[left,right]],gain)))
    result=pd.DataFrame(scoring)
    records.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    result.to_csv(output/"paired.csv",index=False)
    save(output, code=filestamp(__file__), protocol=filestamp(HERE/"HISTORY_QUERY_PROTOCOL.md"),
         prematched=existing["products"]["physical_leads.csv.gz"], issue_predecessor=note["packet_sha256"],
         seed=seed,models=6,updates=2304,new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('checkpoint==384 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def issue(args):
    setup()
    data=torch.load(args.packet,map_location="cpu",weights_only=True)
    with torch.inference_mode():
        ready=config(data,args.native)
        result=forecast(model_for(args.weights),ready,"fine",FEATURE)
    torch.save({"forecast":result},args.output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    command=cli.add_subparsers(dest="action",required=True)
    training=command.add_parser("fit")
    training.add_argument("--seed",type=int,choices=[42,7,109],default=42)
    issued=command.add_parser("issue")
    issued.add_argument("weights",type=Path)
    issued.add_argument("packet",type=Path)
    issued.add_argument("output",type=Path)
    issued.add_argument("--native",action="store_true")
    opt=cli.parse_args()
    if opt.action=="fit":
        output = DESTINATION if opt.seed==42 else HERE/"history_repeat"/str(opt.seed)
        fit(opt.seed,output)
    else:
        issue(opt)
