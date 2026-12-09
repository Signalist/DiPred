"""Train and score matched signed-state output coupling arms."""

import argparse

import pandas as pd
import torch

from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from matched_training import STEPS, fit_model, forecast
from output_state import MODES, OutputState
from plot_gradient_probe import render
from run_band_fit import BAND
from run_gradient_probe import CACHE, TRANSFER, archive, point_scores
from run_temporal import ANCHOR_NAME, OUT as PREVIOUS, designs
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

OUT=HERE/"output_state_runs"


def model(weight):
    trusted(weight.parent,weight.name)
    q=OutputState().cuda().eval()
    q.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return q


def fit(j,seed):
    source,held,target,baseline=designs(j)
    layer=OUT/str(seed)/str(j)
    original=BAND/str(seed)/str(j)
    receipt=trusted(original,"mixed_order.csv")
    draws=pd.read_csv(original/"mixed_order.csv",header=None).to_numpy()
    issued={scope:{ANCHOR_NAME:{s:v[1].cpu() for s in STEPS}} for scope,v in held.items()}
    for name in MODES:
        checkpoints,_=fit_model(OutputState,name,"aligned",source,held["measured_original"],target.cuda(),
                                 draws,layer/name,seed)
        issued["measured_original"][name]=checkpoints
        for scope,ready in held.items():
            if scope!="measured_original":
                issued[scope][name]={s:forecast(model(layer/name/f"step{s}.pt"),ready,name,"aligned") for s in STEPS}
        print("Explicit velocity-state fit",seed,j,name,flush=True)
    file=CACHE/f"frozen-fine-physical-state-{seed}-{j}.pt"
    torch.save(issued,file)
    result=dict(fold=j,issue=file.name,issue_sha256=filestamp(file))
    save(layer,**result,seed=seed,code=filestamp(__file__),architecture=filestamp(HERE/"output_state.py"),
         protocol=filestamp(HERE/"OUTPUT_STATE_PROTOCOL.md"),anchor=baseline["outer_weight"],
         draws=receipt["products"]["mixed_order.csv"],updates=len(draws)*len(MODES),
         new_native_denoises=0,new_confirmation_opened=0)
    return result


def data_for(ledgers,seed):
    original=trusted(TRANSFER,"registration.csv")
    y=torch.load(archive(original,"targets_file","targets_sha256"),map_location="cpu",weights_only=True)
    scored=[]
    for item in ledgers:
        j=item["fold"]
        samples,_,_,n,_=registered_inputs(j)
        a=torch.load(archive(item,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        for scope,r in a.items():
            if scope=="measured_original":
                p,truth,_=samples["held"]
            else:
                p,truth=n[scope],y[f"{j}/{scope}"]
            for step,center in r[ANCHOR_NAME].items():
                forecasts={key:ms[step] for key,ms in r.items()}
                scored.append(point_scores(p,truth,center,forecasts,scope,j).assign(checkpoint=step,seed=seed))
    prior=PREVIOUS/str(seed)
    recorded=trusted(prior,"physical_leads.csv.gz")
    previous=pd.read_csv(prior/"physical_leads.csv.gz",low_memory=False).query(
        'arm in ["native","convolution","state_one","cartesian_signed","simple_refit","history"]')
    scored.append(previous)
    return pd.concat(scored,ignore_index=True),recorded


def report(root,records,**kwargs):
    root.mkdir(exist_ok=True)
    data=records.assign(first=records.mse.where(records.lead.eq(1)),early5=records.mse.where(records.lead.le(5)),
                        late5=records.mse.where(records.lead.ge(16)))
    pairs,absolute=[],[]
    for (scope,checkpoint),group in data.groupby(["scope","checkpoint"]):
        for seed,p in [(0,group),*((s,v) for s,v in group.groupby("seed"))]:
            v=files(p,["arm"],[*METRICS,"utility","energy","alignment"])
            absolute.append(v.groupby("arm").mean().reset_index().assign(scope=scope,checkpoint=checkpoint,seed=seed))
            for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
                matrix=v[metric].unstack("arm")
                for a in MODES:
                    for b in (*MODES,ANCHOR_NAME,"convolution","state_one","cartesian_signed"):
                        if a!=b:
                            pairs.append(dict(scope=scope,checkpoint=checkpoint,seed=seed,metric=metric,
                                              arm=a,reference=b,**boot(matrix[[a,b]],gain)))
    p=pd.DataFrame(pairs)
    p.to_csv(root/"paired.csv",index=False)
    pd.concat(absolute,ignore_index=True).to_csv(root/"absolute.csv",index=False)
    data.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(root,code=filestamp(__file__),protocol=filestamp(HERE/"OUTPUT_STATE_PROTOCOL.md"),
         new_native_denoises=0,new_confirmation_opened=0,**kwargs)
    labels={"native":("Native","#888786"),ANCHOR_NAME:("Frozen fine forecast","#252627"),
            "physical_carry":("Carried velocity residual","#d34932"),"latent_carry":("Immediate emission","#3b8d77"),
            "physical_parallel":("Local independent update","#6e81a3"),"convolution":("Temporal convolution","#9c803a")}
    render(root,root/"figures",labels,384)
    print(p.query('seed==0 and checkpoint==384 and metric=="mse" and arm=="physical_carry"')[
        ["scope","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def run(seed):
    rows,old=data_for([fit(j,seed) for j in (0,1,2)],seed)
    report(OUT/str(seed),rows,seed=seed,updates=len(MODES)*3*384,
           reference=old["products"]["physical_leads.csv.gz"])


def combine(seeds):
    roots=[OUT/str(seed) for seed in seeds]
    manifests=[trusted(p,"physical_leads.csv.gz") for p in roots]
    z=pd.concat([pd.read_csv(p/"physical_leads.csv.gz",low_memory=False) for p in roots],ignore_index=True)
    report(OUT/"replication",z,seeds=seeds,origins=[r["products"]["physical_leads.csv.gz"] for r in manifests])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--combine",type=int,nargs="+")
    args=p.parse_args()
    setup()
    torch.set_num_threads(4)
    if args.combine:
        combine(args.combine)
    else:
        run(args.seed)
