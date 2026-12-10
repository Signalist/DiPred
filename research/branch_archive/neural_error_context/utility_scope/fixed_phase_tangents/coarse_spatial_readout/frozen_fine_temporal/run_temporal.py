"""Train equal-budget frozen-anchor temporal arms and score physical predictions."""

import argparse

import numpy as np
import pandas as pd
import torch

from boundary_data import HALF
from fine_anchor import ANCHOR, HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from issue_boundary import prepare
from matched_training import STEPS, fit_model, forecast, pick
from plot_gradient_probe import render
from run_band_fit import BAND
from run_gradient_probe import CACHE, TRANSFER, archive, point_scores
from run_numerical_refit import join
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from temporal_state import ARMS, FineTemporalState, temporal_features
from train_coverage import gradient

OUT = HERE/"runs"
STRONG = BAND.parent/"comparison"/"replication"
MODELS = list(ARMS)
ANCHOR_NAME = "frozen_fine"


def numerical_support(fields, fold):
    values=dict(observed=fields["x"],native=fields["b"],history=fields["h"],hidden=fields["hidden"],
                rate=torch.tensor([p["rate"] for p in fields["rows"]]))
    return prepare(values,HALF/str(fold)/"auxiliary"/"outer")[2]


def anchor_packet(fold, ids):
    note=trusted(ANCHOR/str(fold),"source.csv")
    if note["source_binding"]!=ids:
        raise ValueError("Training/issued anchor binding changed")
    return torch.load(archive(note,"cache","cache_sha256"),map_location="cpu",weights_only=True),note


def designs(fold):
    measured,numeric,ny,panels,ids=registered_inputs(fold)
    basis,note=anchor_packet(fold,ids)
    m,y,aux=measured["fitting"]
    q=temporal_features(m,aux,basis["fitting"][:len(y)])
    n=temporal_features(numeric,numerical_support(numeric,fold),basis["fitting"][len(y):])
    design=join(q,n)
    fields,_,a=measured["held"]
    ready={"measured_original":temporal_features(fields,a,basis["held"]["measured_original"])}
    for scope,p in panels.items():
        ready[scope]=temporal_features(p,numerical_support(p,fold),basis["held"][scope])
    return design,ready,torch.cat((y,ny)),note


def fitted_model(p):
    trusted(p.parent,p.name)
    model=FineTemporalState().cuda().eval()
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return model


def smoke():
    design,_,y,_=designs(0)
    probe=[0,4,len(y)//2,len(y)//2+4]
    expected=y[probe].cuda()
    diagnostics=[]
    for arm,(method,channels) in ARMS.items():
        torch.manual_seed(42)
        model=FineTemporalState().cuda()
        optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
        q,center,scale=pick(design,channels,probe)
        standard=(expected-center).square().mean().item()
        for step in range(33):
            p,state=model(q,center,scale,method)
            error=(expected-p).square().mean()
            energy=(p-center).square().mean().item()
            if step==0:
                assert torch.equal(p,center) and state.var()>0
            optim.zero_grad(set_to_none=True)
            (error/standard).backward()
            norms=[gradient(layer).item() for layer in model.children()]
            if step==1:
                assert min(norms)>0
            diagnostics.append(dict(arm=arm,step=step,mse=error.item(),energy=energy,
                                    state_variance=state.var().item(),params=sum(p.numel() for p in model.parameters()),
                                    **{name+"_gradient":v for (name,_),v in zip(model.named_children(),norms)}))
            if step!=32:
                optim.step()
        assert error.item()<standard
    folder=HERE/"smoke"
    folder.mkdir(exist_ok=True)
    metrics=pd.DataFrame(diagnostics)
    metrics.to_csv(folder/"four_source_windows.csv",index=False)
    save(folder,code=filestamp(__file__),model=filestamp(HERE/"temporal_state.py"),seed=42,
         data=filestamp(ANCHOR/"0"/"receipt.json"),windows=probe,updates=32*len(ARMS),
         new_native_denoises=0,new_confirmation_opened=0)
    print(metrics.query("step in [0,1,32]")[["arm","step","mse","state_variance","params"]].to_string(index=False))


def train_fold(fold,seed):
    base=OUT/str(seed)/str(fold)
    signature = dict(code=filestamp(__file__),model=filestamp(HERE/"temporal_state.py"),
                     frozen=filestamp(ANCHOR/str(fold)/"receipt.json"),protocol=filestamp(HERE/"PROTOCOL.md"))
    fits=BAND/str(seed)/str(fold)
    relevant=trusted(fits,"mixed_order.csv")["products"]["mixed_order.csv"]
    if (base/"receipt.json").is_file():
        note=trusted(base,"mixed_order.csv")
        if all(note[k]==v for k,v in signature.items()):
            archive(note,"issue","issue_sha256")
            return note
    source,held,target,binding=designs(fold)
    prior=held["measured_original"]
    index=pd.read_csv(fits/"mixed_order.csv",header=None).to_numpy()
    assert index.shape==(384,4) and index.max()<len(target)
    forecasts={s:{} for s in held}
    for arm,(mode,key) in ARMS.items():
        paths,_=fit_model(FineTemporalState,mode,key,source,prior,target.cuda(),index,base/arm,seed)
        forecasts["measured_original"][arm]=paths
        for scope,p in held.items():
            if scope!="measured_original":
                forecasts[scope][arm]={s:forecast(fitted_model(base/arm/f"step{s}.pt"),p,mode,key) for s in STEPS}
        print("Frozen fine temporal fit",seed,fold,arm,flush=True)
    for scope,(q,center,scale) in held.items():
        forecasts[scope][ANCHOR_NAME]={s:center.cpu() for s in STEPS}
    issued=CACHE/f"frozen-fine-temporal-forecast-{seed}-{fold}.pt"
    torch.save(forecasts,issued)
    base.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(index).to_csv(base/"mixed_order.csv",index=False,header=False)
    save(base,**signature,seed=seed,fold=fold,source_size=len(target),updates=len(index)*len(ARMS),
         issue=issued.name,issue_sha256=filestamp(issued),preregistered_draws=relevant,
         anchor_weight=binding["outer_weight"],new_native_denoises=0,new_confirmation_opened=0)
    return trusted(base,"mixed_order.csv")


def scoring(issued,seed):
    identity=trusted(TRANSFER,"registration.csv")
    numerical=torch.load(archive(identity,"targets_file","targets_sha256"),map_location="cpu",weights_only=True)
    records=[]
    for note in issued:
        fold=note["fold"]
        result=torch.load(archive(note,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        measured,_,_,held,ids=registered_inputs(fold)
        for scope,p in result.items():
            if scope=="measured_original":
                q,y,_=measured["held"]
            else:
                q,y=held[scope],numerical[f"{fold}/{scope}"]
            for step,anchor in p[ANCHOR_NAME].items():
                views={**{arm:steps[step] for arm,steps in p.items()},"native":q["b"],"history":q["h"]}
                records.append(point_scores(q,y,anchor,views,scope,fold).assign(seed=seed,checkpoint=step))
    stage=STRONG
    prior=trusted(stage,"physical_leads.csv.gz")
    old=pd.read_csv(stage/"physical_leads.csv.gz",low_memory=False).query(
        'arm in ["cartesian_signed","simple_768","simple_capacity_768","simple_refit","ordinary_ridge","reference"]')
    old=old[~old.duplicated(["scope","fold","group","file","boundary","rate","lead","arm"])].assign(seed=seed)
    references=[old.assign(checkpoint=s) for s in STEPS]
    data=pd.concat([*records,*references],ignore_index=True)
    keys=["scope","fold","group","file","boundary","rate","lead","seed","checkpoint","arm"]
    if data.duplicated(keys).any():
        raise ValueError("Scored predictions are not keyed uniquely")
    actual=data.query('checkpoint==384 and arm==@ANCHOR_NAME')
    original=pd.read_csv(stage/"physical_leads.csv.gz",low_memory=False).query('seed==42 and checkpoint==384 and arm=="fine"')
    replay=actual.merge(original,on=keys[:7],validate="one_to_one")
    assert len(replay)==len(actual)==len(original)
    np.testing.assert_allclose(replay.mse_x,replay.mse_y,rtol=5e-6,atol=9e-10)
    return data,prior


def summarize(data):
    scoring=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                        late5=data.mse.where(data.lead.ge(16)))
    contrasts,absolute=[],[]
    for (scope,checkpoint),rows in scoring.groupby(["scope","checkpoint"]):
        for seed,frame in [(0,rows),*((int(s),p) for s,p in rows.groupby("seed"))]:
            risks=files(frame,["arm"],[*METRICS,"energy","alignment","utility"])
            absolute.append(risks.groupby("arm").mean().reset_index().assign(scope=scope,checkpoint=checkpoint,seed=seed))
            for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
                matrix=risks[metric].unstack("arm")
                for a in MODELS:
                    for b in (ANCHOR_NAME,"convolution","convolution_misaligned","state_one","cartesian_signed","simple_refit","native"):
                        if a!=b and b in matrix:
                            contrasts.append(dict(scope=scope,checkpoint=checkpoint,seed=seed,metric=metric,arm=a,
                                                  reference=b,**boot(matrix[[a,b]],gain)))
    return pd.DataFrame(contrasts),pd.concat(absolute,ignore_index=True)


def run(seed):
    notes=[train_fold(j,seed) for j in (0,1,2)]
    data,prior=scoring(notes,seed)
    paired,absolute=summarize(data)
    base=OUT/str(seed)
    paired.to_csv(base/"paired.csv",index=False)
    absolute.to_csv(base/"absolute.csv",index=False)
    data.to_csv(base/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(base,seed=seed,code=filestamp(__file__),model=filestamp(HERE/"temporal_state.py"),
         anchors=[note["frozen"] for note in notes],reference=prior["products"]["physical_leads.csv.gz"],
         updates=sum(note["updates"] for note in notes),new_native_denoises=0,new_confirmation_opened=0)
    print(paired.query('checkpoint==384 and seed==0 and metric=="mse" and reference in ["frozen_fine","convolution"]')
          [["scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    return base


def combine(seeds):
    sources=[OUT/str(s) for s in seeds]
    repeated=pd.concat([pd.read_csv(p/"physical_leads.csv.gz",low_memory=False)
                        for p in sources],ignore_index=True)
    for p in sources:
        trusted(p,"physical_leads.csv.gz")
    base=OUT/"replication"
    base.mkdir(exist_ok=True)
    p,a=summarize(repeated)
    p.to_csv(base/"paired.csv",index=False)
    a.to_csv(base/"absolute.csv",index=False)
    repeated.to_csv(base/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(base,seeds=seeds,sources=[filestamp(p/"receipt.json") for p in sources],code=filestamp(__file__),
         new_native_denoises=0,new_confirmation_opened=0)
    return base


def plot(base):
    labels={"native":("Native","#888786"),ANCHOR_NAME:("Frozen fine forecast","#252627"),
            "convolution":("Temporal convolution","#3b8d77"),"state_one":("One-state","#3786b8"),
            "state_four":("Four-state","#d34932"),"cartesian_signed":("Linear fine readout","#a77934")}
    render(base,base/"figures",labels,384)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--combine",nargs="+",type=int)
    args=parser.parse_args()
    setup()
    torch.set_num_threads(4)
    if args.smoke:
        smoke()
    elif args.combine:
        plot(combine(args.combine))
    else:
        plot(run(args.seed))
