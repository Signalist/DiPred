"""Stream the raw transport, regularization and factorial records into one CSV."""
import argparse
from collections import defaultdict
import csv
import json
import lzma
import shutil
from pathlib import Path

import numpy as np
import torch

from .cl_correlation import FIELDS
from .cl_evaluate import EVAL
from .cl_results import COLUMNS, columns, confidence, origin
from .cl_source import SEEDS
from .cl_spacetime import CL_ARMS, COARSE, LOCK, NOCL, OUT, SWEEP
from .cl_train import RESULTS, name
from .common import OUT as REPOSITORY_RESULTS

HEADER = [*COLUMNS,*[k for k in FIELDS if k not in COLUMNS]]
PREDICTION = ("physical_mse","mean_mse","dynamic_mse","dynamic_phase","phase_alignment_error","fluctuation_ratio")


def transport(writer):
    profiles=defaultdict(lambda: [0.,0])
    count=0
    for path in (OUT/"correlation.csv",OUT/"long-lag.csv"):
        idx={k:i for i,k in enumerate(HEADER)}
        with path.open() as handle:
            src=csv.reader(handle)
            cols=[idx[k] for k in next(src)]
            val_idx=FIELDS.index("value")
            for source in src:
                row=[""]*len(HEADER)
                row[0]="transport-"+path.stem
                for i,v in zip(cols,source):
                    row[i]=v
                row[idx["value"]]=format(float(source[val_idx]),".9g")
                writer.writerow(row)
                count+=1
                if row[idx["metric"]] in ("fixed_lag","best_lag","fit_selected_lag"):
                    lag=int(row[idx["time_lag"]])
                    if not lag:
                        continue
                    band=next(label for lo,hi,label in [(1,5,"1-5"),(6,20,"6-20"),(21,60,"21-60"),(61,120,"61-120"),(121,179,"121-179")]
                              if lo<=lag<=hi)
                    group=tuple(row[idx[k]] for k in ("split","region","residual_kind","metric"))+(band,)
                    p=profiles[group]
                    p[0]+=float(source[val_idx])
                    p[1]+=1
        print(path.name,count,flush=True)
    return [{"split":s,"region":r,"residual_kind":k,"metric":m,"lag_band":b,"value":v[0]/v[1],"records":v[1]}
            for (s,r,k,m,b),v in sorted(profiles.items())]


def numeric(write,row,metric,value,**extra):
    n=float(value)
    assert np.isfinite(n),(row,metric,n)
    write({**row,**extra,"metric":metric,"value":n})


def read_experiment(arm,seed,stage):
    eid=name(arm,seed,stage,"fit")
    cp=RESULTS/(eid+".pt")
    config=torch.load(cp,map_location="cpu")["config"]
    return eid,cp,config


def training(write,arm,seed,stage):
    eid,cp,cfg=read_experiment(arm,seed,stage)
    hdr=columns(eid,cfg,cp.name)
    for field in ("steps","backbone_calls","training_parameter_count"):
        numeric(write,hdr,field,cfg[field],split="training")
    with cp.with_suffix(".csv").open() as handle:
        for row in csv.DictReader(handle):
            step=int(row["training_step"])
            for k,v in row.items():
                if k!="training_step" and v:
                    numeric(write,hdr,k,v,split="training",training_step=step)
            if row.get("cl_grad_norm"):
                cl=float(row["cl_grad_norm"])*arm.weight
                p=float(row["prediction_grad_norm"])
                numeric(write,hdr,"weighted_cl_gradient_norm",cl,split="training",training_step=step)
                numeric(write,hdr,"weighted_gradient_ratio",cl/max(p,1.e-20),split="training",training_step=step)
    return eid,hdr


def scores(write,arm,eid,hdr,role,leads):
    suffix="" if leads==180 else "-h360"
    e=torch.load(EVAL/f"{eid}-{role}-B-legal{suffix}.pt",map_location="cpu")
    assert e["leads"]==leads if "leads" in e else leads==180
    sample=defaultdict(lambda:defaultdict(list))
    for batch in e["results"]:
        for i,t in enumerate(batch["meta"]):
            out=dict(hdr,**origin(t,role),task="B",prediction_horizon=leads)
            for j,data in batch["frame"].items():
                for k,a in data.items():
                    for c,ch in enumerate(("u","v")):
                        for t0,v in enumerate(a[i,c]):
                            if k!="increment_mse" or j or t0:
                                numeric(write,out,k,v,window_id=j+1,lead=20*j+t0+1,channel=ch)
            for j,data in batch["window"].items():
                for k,a in data.items():
                    values=a[i].flatten()
                    for c,v in enumerate(values):
                        numeric(write,out,k,v,window_id=j+1,channel=("u","v")[c] if len(values)==2 else "")
            for seg,data in batch["segments"].items():
                for k,a in data.items():
                    for c,v in enumerate(a[i]):
                        numeric(write,out,k,v,segment=seg,channel=("u","v")[c])
                    if k in PREDICTION:
                        sample[seg,k][out["trajectory_id"]].append(float(a[i].mean()))
    return sample


def results(write):
    aggregate=defaultdict(lambda:defaultdict(list))
    for seed in SEEDS:
        for arm in (NOCL,*COARSE):
            eid,hdr=training(write,arm,seed,"st-coarse")
            metrics=torch.load(OUT/(eid+"-cal.pt"),map_location="cpu")
            for record in metrics["by_origin"]:
                hdr0=origin(record,"calibration")
                hdr0["split"]="source_calibration_coarse"
                for k,v in zip(metrics["metrics"],record["values"]):
                    numeric(write,{**hdr,**hdr0},k,v,task="B",segment="1-180",prediction_horizon=180)
        for arm in (NOCL,*SWEEP,*CL_ARMS):
            eid,hdr=training(write,arm,seed,"closed")
            for leads,roles in ((180,("calibration","test","cylinder")),(360,("test",))):
                if leads==360 and arm not in (NOCL,*CL_ARMS):
                    continue
                for role in roles:
                    e=scores(write,arm,eid,hdr,role,leads)
                    for (seg,k),trajectories in e.items():
                        for f,vals in trajectories.items():
                            aggregate[arm,role,leads,seg,k][f].append(float(np.mean(vals)))
    summaries=[]
    bootstrap_keys=("gain","lower95","upper95","trajectories")
    for (arm,role,leads,seg,k),b in list(aggregate.items()):
        if arm==NOCL:
            continue
        a=aggregate.get((NOCL,role,leads,seg,k),{})
        complete=set(a)==set(b) and all(len(a[f])==len(b[f])==len(SEEDS) for f in a)
        if not complete:
            if k in ("physical_mse","mean_mse","dynamic_mse","fluctuation_ratio"):
                raise ValueError(("missing matched scores",arm,role,leads,seg,k))
            continue
        hdr=dict(experiment_id=f"paired-{arm.method}-{arm.variant}-{arm.weight:g}",method=arm.method,
                 contrastive_type=arm.variant,cl_enabled=1,cl_weight=arm.weight,task="B",
                 split=role,prediction_horizon=leads,segment=seg,reference_method="matched No-CL")
        v0=float(np.mean([np.mean(v) for v in a.values()])) if a else None
        v1=float(np.mean([np.mean(v) for v in b.values()]))
        assert v0 is not None
        s=dict(method=arm.method,variant=arm.variant,weight=arm.weight,role=role,leads=leads,
               segment=seg,metric=k,no_cl=v0,cl=v1)
        if k!="fluctuation_ratio":
            stats=confidence(a,b)
            for m,v in zip(bootstrap_keys,stats):
                numeric(write,hdr,k+"_"+m,v)
            s.update(zip(bootstrap_keys,stats))
        else:
            numeric(write,hdr,k+"_no_cl",v0)
            numeric(write,hdr,k+"_cl",v1)
        if role in ("test","cylinder") and seg in (f"1-{leads}","121-180","181-360"):
            summaries.append(s)
    return summaries


def prepare_transport():
    archive=OUT/"transport-body.csv.xz"
    receipt=OUT/"transport-summary.json"
    if archive.exists() and receipt.exists():
        return archive,json.loads(receipt.read_text())
    path=archive.with_suffix(".partial")
    with lzma.open(path,"wt",preset=4,encoding="utf-8",newline="") as f:
        profiles=transport(csv.writer(f))
    path.replace(archive)
    receipt.write_text(json.dumps(profiles,indent=2)+"\n")
    return archive,profiles


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=REPOSITORY_RESULTS/"spacetime-gram-long.csv.xz")
    p.add_argument("--prepare-transport",action="store_true")
    a=p.parse_args()
    assert LOCK.exists()
    body,profiles=prepare_transport()
    if a.prepare_transport:
        print("Prepared complete transport body",body.stat().st_size,flush=True)
        return
    count=0
    pending=a.output.with_suffix(".partial")
    with lzma.open(pending,"wt",preset=5,encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(HEADER)
        def write(row):
            nonlocal count
            writer.writerow([row.get(c,"") for c in HEADER])
            count+=1
        summary=results(write)
        print("Training and forecast rows",count,flush=True)
        for p0 in profiles:
            write(dict(experiment_id="transport-summary",split=p0["split"],region=p0["region"],
                       residual_kind=p0["residual_kind"],metric=p0["metric"]+"_mean",
                       segment=p0["lag_band"],value=p0["value"],sample_count=p0["records"]))
    # Concatenated XZ members decompress to one CSV with exactly one header.
    with pending.open("ab") as f, body.open("rb") as src:
        shutil.copyfileobj(src,f)
    pending.replace(a.output)
    (OUT/"summary.json").write_text(json.dumps(dict(summary=summary,transport=profiles),indent=2)+"\n")
    print(a.output,a.output.stat().st_size,flush=True)


if __name__=="__main__":
    main()
