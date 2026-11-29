"""Fixed-case end-to-end publication and interleaved GPU timing."""
from statistics import median
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch

from research.corrector_anchored_history.publication import load_publisher
from research.corrector_cross_window_spacetime.publication import case_index
from research.corrector_history_free_refinement.deploy import Publisher
from research.corrector_incremental_structure.teachers import full_teacher
from research.corrector_residual_feedback.data import LABELS
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import tensor_sha

from .experiment import load, row
from .model import design, historical_residual
from .protocol import OUT


class PreviousRelease(NamedTuple):
    trajectory: str
    target: tuple
    version: str
    native: torch.Tensor


def issue(native,head,observed,trajectory,current,version,branch,scale,previous=None,earlier=None):
    assert previous is None or earlier is None
    history=None
    if branch!="CR0":
        if previous is None:
            assert earlier is not None
            previous=PreviousRelease(trajectory,(current-20,current),version,native.native(earlier))
        assert (previous.trajectory,previous.target,previous.version)==(trajectory,(current-20,current),version)
        history=historical_residual(observed,previous.native)
    estimate=native.native(observed)
    inputs=design(observed,estimate,native.norm,scale,branch,history)
    return estimate.double()+(head(inputs)*scale).double(), PreviousRelease(trajectory,(current,current+20),version,estimate)


@torch.inference_mode()
def benchmark(study,view,records,choices,initial):
    case,ix=case_index(view)
    data=view.data
    observed,earlier,previous=data.x[ix],data.previous_x[ix],data.previous_p[ix]
    backbone=study.triplets.source.backbone
    teacher,_=full_teacher(study,observed.device)
    native=Publisher(backbone,teacher,study.norm,study.cfg["external_rms"],study.scale)
    publisher=load_publisher("B",native=native)
    p=case["start"]+20
    scope=case["file"]
    device=observed.device
    plans={}
    def add(name,policy,fn,modules,slots=0,trainable=0):
        size=sum(p.numel() for m in modules for p in m.parameters())
        assert not any(p.requires_grad for m in modules for p in m.parameters())
        plans[name,policy]=(fn,size,slots,trainable)

    add("Native","hot",lambda:native.native(observed),(backbone,))
    add("S3","hot",lambda:native(observed),(backbone,teacher))
    add("B_old","hot",lambda:publisher.issue(observed,p).forecast,(backbone,teacher,publisher.i0))
    for name in dict.fromkeys(("R-local_MSE","R-endpoint_MSE",choices["extended"]["arm"],choices["pressure"]["arm"])):
        rec=records[name]
        model=load(rec,6000,device,initial).requires_grad_(False)
        branch=rec["specification"]["branch"]
        version=row(rec,6000)["sha256"]
        cache=PreviousRelease(scope,(p-20,p),version,previous)
        def release(cold=False,net=model,kind=branch,identity=version,prior=cache):
            return issue(native,net,observed,scope,p,identity,kind,study.scale,
                         previous=None if cold else prior,earlier=earlier if cold else None)[0]
        h=historical_residual(observed,previous)
        offline=(data.p[ix].double()+(model(design(observed,data.p[ix],study.norm,study.scale,branch,h))*study.scale).double())
        torch.testing.assert_close(offline,release(),rtol=0,atol=1e-6)
        params=sum(v.numel() for v in model.parameters())
        cached=previous.numel()*previous.element_size() if branch!="CR0" else 0
        add(name,"hot",release,(backbone,model),cached,params)
        if branch!="CR0":
            torch.testing.assert_close(release(),release(True),rtol=0,atol=1e-6)
            add(name,"recompute",lambda fn=release:fn(True),(backbone,model),trainable=params)

    traces=[]
    for (name,policy),(fn,_,_,_) in plans.items():
        labels=[]
        def hook(_,args):
            assert args[0].shape[0]==1
            if len(labels)%4==0:
                assert not torch.count_nonzero(args[0])
            labels.append(int(args[1].item()))
        subscription=backbone.net.register_forward_pre_hook(hook)
        try:
            y=fn()
        finally:
            subscription.remove()
        assert labels==LABELS*(2 if policy=="recompute" else 1)
        traces.append(dict(model=name,phase=policy,labels=labels,output_sha256=tensor_sha(y)))
    rounds=[]
    keys=list(plans)
    gen=np.random.default_rng(42)
    for repeat in range(-5,25):
        for index in gen.permutation(len(keys)):
            key=keys[index]
            torch.cuda.synchronize(device)
            start_memory=torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            started=perf_counter()
            plans[key][0]()
            torch.cuda.synchronize(device)
            ms=(perf_counter()-started)*1000
            peak=torch.cuda.max_memory_allocated(device)
            if repeat>=0:
                rounds.append(dict(model=key[0],phase=key[1],round=repeat,ms=ms,peak_bytes=peak,incremental_bytes=peak-start_memory))
    results=[]
    base={r["round"]:r["ms"] for r in rounds if r["model"]=="Native"}
    for (name,mode),(_,params,cache,trainable) in plans.items():
        rows=[r for r in rounds if (r["model"],r["phase"])==(name,mode)]
        results.append(dict(model=name,phase=mode,parameters=params,trainable_parameters=trainable,
                            cache_bytes=cache,median_ms=median(r["ms"] for r in rows),
                            paired_delta_native_ms=median(r["ms"]-base[r["round"]] for r in rows),
                            peak_bytes=max(r["peak_bytes"] for r in rows),incremental_bytes=max(r["incremental_bytes"] for r in rows),
                            runs=len(rows),batch=1,precision="FP32",device=torch.cuda.get_device_name(device)))
    keyed_table(OUT/"inference_cost.csv",results)
    keyed_table(OUT/"inference_rounds.csv",rounds)
    return dict(fixed_case=case,traces=traces,iterations=25,warmup=5)


@torch.inference_mode()
def fields(study,view,records,choices,initial):
    case,ix=case_index(view)
    data=view.data
    x,p,y=(a[ix] for a in (data.x,data.p,data.y))
    h=historical_residual(x,data.previous_p[ix])
    values={"history19":h[0,:,-2],"history20":h[0,:,-1],"true1":(y-p)[0,:,0],"true2":(y-p)[0,:,1],
            "observed_flow_jump":(y[:,:,0]-x[:,:,-1])[0]}
    chosen=choices["extended"]["arm"]
    for name in dict.fromkeys(("R-local_legacy","R-endpoint_legacy","R-endpoint_FLOW-A",chosen)):
        fit=records[name]
        net=load(fit,6000,x.device,initial)
        estimate=net(design(x,p,study.norm,study.scale,fit["specification"]["branch"],h))*study.scale
        values[name+"_lead1"]=estimate[0,:,0]
    rows=[dict(field=label,channel=channel,iy=iy,ix=ix,value=number)
          for label,tensor in values.items() for channel,plane in zip(("u","v"),tensor.tolist())
          for iy,line in enumerate(plane) for ix,number in enumerate(line)]
    keyed_table(OUT/"fixed_fields.csv",rows)
