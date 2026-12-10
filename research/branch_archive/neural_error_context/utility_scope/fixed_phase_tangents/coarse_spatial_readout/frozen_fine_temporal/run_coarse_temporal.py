"""Fit the time-centered coarse decoder against unrestricted and fine-only controls."""

import argparse

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from coarse_temporal import ARMS, DynamicCoarseReadout
from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from hidden_resolution import grow
from matched_training import STEPS, fit_model, forecast
from plot_gradient_probe import render
from run_band_fit import BAND
from run_gradient_probe import CACHE, TRANSFER, archive, point_scores
from run_temporal import ANCHOR_NAME, OUT as FINE, designs, fitted_model
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

OUT=HERE/"coarse_runs"


def load(weight):
    trusted(weight.parent,weight.name)
    model=DynamicCoarseReadout().cuda().eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return model


def fit(fold,seed):
    source,held,truth,note=designs(fold)
    box=BAND/str(seed)/str(fold)
    stamp=trusted(box,"mixed_order.csv")
    indices=pd.read_csv(box/"mixed_order.csv",header=None).to_numpy()
    baseline=FINE/str(seed)/str(fold)
    old=trusted(baseline,"mixed_order.csv")
    reference=torch.load(archive(old,"issue","issue_sha256"),map_location="cpu",weights_only=True)
    for name,inputs in held.items():
        before=reference[name]["convolution"][384]
        replay=forecast(fitted_model(baseline/"convolution"/"step384.pt"),inputs,"convolution","aligned")
        assert torch.equal(before,replay)
    root=OUT/str(seed)/str(fold)
    points={scope:{ANCHOR_NAME:{s:ready[1].cpu() for s in STEPS}} for scope,ready in held.items()}
    for arm in ARMS:
        results,_=fit_model(DynamicCoarseReadout,arm,"aligned",source,held["measured_original"],
                            truth.cuda(),indices,root/arm,seed)
        points["measured_original"][arm]=results
        for scope,ready in held.items():
            if scope!="measured_original":
                points[scope][arm]={s:forecast(load(root/arm/f"step{s}.pt"),ready,arm,"aligned") for s in STEPS}
        print("Coarse temporal fit",seed,fold,arm,flush=True)
    out=CACHE/f"frozen-temporal-coarse-{seed}-{fold}.pt"
    torch.save(points,out)
    save(root,code=filestamp(__file__),protocol=filestamp(HERE/"DYNAMIC_COARSE_PROTOCOL.md"),
         architecture=filestamp(HERE/"coarse_temporal.py"),shared_encoder=filestamp(HERE/"temporal_state.py"),
         issue=out.name,issue_sha256=filestamp(out),anchor=note["outer_weight"],
         mixed_order=stamp["products"]["mixed_order.csv"],fold=fold,seed=seed,
         previous_fine_replayed_exactly=True,updates=len(ARMS)*len(indices),
         new_native_denoises=0,new_confirmation_opened=0)
    return {"issue":out.name,"issue_sha256":filestamp(out),"fold":fold}


def components(delta,centered):
    coarse=grow(F.avg_pool3d(delta,(1,8,8)),8)
    static=coarse.mean(2,keepdim=True)
    motion=coarse-static
    fine=delta-coarse
    if centered:
        assert static.abs().max()<9e-8
    n=delta.flatten(1).shape[1]
    energy=delta.square().flatten(1).sum(1)/n
    accounted=(static.expand_as(delta).square()+motion.square()+fine.square()).flatten(1).sum(1)/n
    torch.testing.assert_close(energy,accounted,rtol=2e-5,atol=1e-10)
    return static,motion,fine


def score(receipts,seed):
    book=trusted(TRANSFER,"registration.csv")
    numeric=torch.load(archive(book,"targets_file","targets_sha256"),map_location="cpu",weights_only=True)
    all_=[]
    for proof in receipts:
        j=proof["fold"]
        m,_,_,p,_=registered_inputs(j)
        v=torch.load(archive(proof,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        for scope,items in v.items():
            if scope=="measured_original":
                fields,y,_=m["held"]
            else:
                fields,y=p[scope],numeric[f"{j}/{scope}"]
            for step,anchor in items[ANCHOR_NAME].items():
                points={a:f[step] for a,f in items.items()}
                point=point_scores(fields,y,anchor,points,scope,j)
                all_.append(point.assign(seed=seed,checkpoint=step,role="held"))
                if step==384:
                    for key,way in ARMS.items():
                        part=components(points[key]-anchor,way[1])
                        probes={key+"_"+name:anchor+d for name,d in zip(("coarse_mean","coarse_motion","fine"),part)}
                        checked=point_scores(fields,y,anchor,probes,scope,j)
                        measured=point[point.arm.eq(key)].utility.to_numpy().reshape(-1,20).mean(1)
                        summation=checked.groupby("arm",sort=False).utility.apply(lambda z:z.to_numpy().reshape(-1,20).mean(1))
                        np.testing.assert_allclose(measured,np.stack(summation).sum(0),rtol=2e-4,atol=4e-10)
                        all_.append(checked.assign(seed=seed,checkpoint=step,role="component"))
    original=FINE/str(seed)
    proof=trusted(original,"physical_leads.csv.gz")
    old=pd.read_csv(original/"physical_leads.csv.gz",low_memory=False).query(
        'arm in ["convolution","state_one","cartesian_signed","native","history","reference","simple_refit"]')
    return pd.concat([*all_,old.assign(role="held")],ignore_index=True),proof


def summarize(full):
    data=full.assign(first=full.mse.where(full.lead.eq(1)),early5=full.mse.where(full.lead.le(5)),
                     late5=full.mse.where(full.lead.ge(16)))
    rows,absolute=[],[]
    for (scope,step),part in data.groupby(["scope","checkpoint"]):
        for seed,p in [(0,part),*((s,v) for s,v in part.groupby("seed"))]:
            risk=files(p,["arm"],[*METRICS,"energy","alignment","utility"])
            absolute.append(risk.groupby("arm").mean().reset_index().assign(scope=scope,checkpoint=step,seed=seed))
            for m in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
                r=risk[m].unstack("arm")
                for a in ARMS:
                    for b in (ANCHOR_NAME,"convolution","state_one","joint_convolution","dynamic_convolution","cartesian_signed"):
                        if a!=b:
                            rows.append(dict(scope=scope,checkpoint=step,seed=seed,metric=m,arm=a,reference=b,
                                             **boot(r[[a,b]],gain)))
    return pd.DataFrame(rows),pd.concat(absolute,ignore_index=True)


def write(base,data,**extra):
    base.mkdir(exist_ok=True)
    p,a=summarize(data)
    p.to_csv(base/"paired.csv",index=False)
    a.to_csv(base/"absolute.csv",index=False)
    data.to_csv(base/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(base,code=filestamp(__file__),protocol=filestamp(HERE/"DYNAMIC_COARSE_PROTOCOL.md"),
         new_native_denoises=0,new_confirmation_opened=0,**extra)
    labels={"native":("Native","#888786"),ANCHOR_NAME:("Frozen fine forecast","#252627"),
            "convolution":("Fine temporal convolution","#377cab"),"joint_convolution":("Unrestricted coarse + fine","#ab9033"),
            "dynamic_convolution":("Centered coarse + fine convolution","#3b8d77"),"dynamic_state":("Centered coarse + fine state","#d34932")}
    render(base,base/"figures",labels,384)
    print(p.query('seed==0 and checkpoint==384 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def run(seed):
    notes=[fit(j,seed) for j in (0,1,2)]
    data,old=score(notes,seed)
    write(OUT/str(seed),data,seed=seed,updates=3*len(ARMS)*384,
          fine=old["products"]["physical_leads.csv.gz"])


def combine(seeds):
    dirs=[OUT/str(s) for s in seeds]
    for d in dirs:
        trusted(d,"physical_leads.csv.gz")
    full=pd.concat([pd.read_csv(d/"physical_leads.csv.gz",low_memory=False) for d in dirs],ignore_index=True)
    write(OUT/"replication",full,seeds=seeds,origins=[filestamp(d/"receipt.json") for d in dirs])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",default=42,type=int)
    p.add_argument("--combine",nargs="+",type=int)
    a=p.parse_args()
    setup()
    torch.set_num_threads(4)
    if a.combine:
        combine(a.combine)
    else:
        run(a.seed)
