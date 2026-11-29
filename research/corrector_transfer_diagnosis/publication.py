"""Interleave paired publication measurements on the same verified input."""
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from research.corrector_anchored_history.publication import Publisher, load_cache, load_publisher, save_release
from research.corrector_history_free_refinement.deploy import Publisher as NativePublisher
from research.corrector_incremental_factorial.core import load_head, step_row
from research.corrector_incremental_structure.model import inputs
from research.corrector_incremental_structure.teachers import full_teacher
from research.corrector_remaining_residual_transfer.publication import TransferPublisher
from research.corrector_residual_feedback.data import LABELS
from research.corrector_residual_feedback.model import base
from research.corrector_simple_baseline.fit import table
from research.corrector_window_study.data import read_json, tensor_sha

from .candidates import candidate_output
from .metrics import grouped
from .protocol import OUT


@torch.inference_mode()
def benchmark(study,view,frozen,basis):
    config=read_json(OUT/"evaluation_plan.json")["latency"]
    index=next(i for i,r in enumerate(view.data.cases) if r["file"]=="26700_0.h5" and r["start"]==400)
    ix=slice(index,index+1)
    x,earlier=view.data.x[ix],view.data.previous_x[ix]
    device=x.device
    issue=view.data.cases[index]["start"]+20
    teacher,_=full_teacher(study,device)
    native=NativePublisher(study.triplets.source.backbone,teacher,study.norm,study.cfg["external_rms"],study.scale)
    b=load_publisher("B",native=native)
    initial=b.issue(x,issue)
    previous=b.issue(earlier,issue-20)
    path=study.cache/"latency_previous_release.pt"
    save_release(path,previous)
    cache=load_cache(path,device)
    amount=sum(v.numel()*v.element_size() for v in cache[3:])
    assert cache.version==b.version and cache.target==(issue-20,issue)
    previous_file=path.stat().st_size
    plans={}
    params={}
    traces=[]
    backbone=native.backbone
    for name,fn,models in (("Native",lambda:native.native(x),(backbone,)),
                           ("S3",lambda:native(x),(backbone,native.s3)),
                           ("B",lambda:b.issue(x,issue),(backbone,native.s3,b.i0))):
        plans[name,"release"]=fn
        params[name]=(sum(p.numel() for model in models for p in model.parameters()),0)
    plans["B","base"]=lambda:b.build_baseline(x,issue)
    plans["B","cache_read"]=lambda:load_cache(path,device)
    latest=frozen["selections"]["extended"]
    early=frozen["selections"]["early"]
    candidates={(name,6000):name for name in ("ID_TM2","AE0_EN","AE1_EN",*frozen["optional"])}
    for user_choice in (latest,early):
        name,step=user_choice["arm"],user_choice["step"]
        if name in frozen["models"]:
            candidates.setdefault((name,step),f"{name}@{step}")
    for (arm,step),label in candidates.items():
        entry=frozen["models"][arm]
        spec=entry["spec"]
        row=step_row(spec,step)
        net=load_head(spec,row,basis,device).eval().requires_grad_(False)
        cfg=spec["config"]["model"]
        historical=bool(cfg["history"])
        if entry["kind"]=="anchored":
            system=Publisher(native,b.i0,b.i0_scale,b.norm,spec["config"]["scale"],b.version,net,cfg,b.weights)
            hot=lambda sys=system:sys.issue(x,issue,previous=cache).forecast
            miss=lambda sys=system:sys.issue(x,issue).forecast
            cold=lambda sys=system:sys.issue(x,issue,earlier=earlier).forecast
            feature=system.features(x,initial.baseline,cache if historical else None)
            base_fn=lambda sys=system:sys.build_baseline(x,issue)
            try:
                system.issue(x,issue,previous=cache._replace(version="wrong"))
            except ValueError:
                pass
            else:
                raise AssertionError("Reference version mismatch accepted")
            try:
                system.issue(x,issue,previous=cache._replace(target=(0,20)))
            except ValueError:
                pass
            else:
                raise AssertionError("Wrong cache identity accepted")
            modules=(backbone,native.s3,b.i0,net)
        else:
            system=TransferPublisher(NativePublisher(backbone,native.s3,native.norm,native.s3_scale,spec["config"]["scale"]),
                                     net,cfg,cfg.get("history_fields",("R",) if historical else ()))
            if historical:
                hot=lambda sys=system:sys.issue(x,cache.native,cache.s3).forecast
                cold=lambda sys=system:sys.issue(x,earlier=earlier).forecast
            else:
                hot=lambda sys=system:sys.issue(x).forecast
                cold=None
            miss=lambda:b.issue(x,issue).forecast
            feature=SimpleNamespace(base=base(x,initial.baseline.native,study.norm),current=initial.baseline.s3,
                                    scale=spec["config"]["scale"],true=x.double()-cache.native.double(),historical=cache.s3)
            base_fn=lambda:native(x)
            modules=(backbone,native.s3,net)
        assert all(not p.requires_grad for module in modules for p in module.parameters())
        params[label]=(sum(p.numel() for module in modules for p in module.parameters()),sum(p.numel() for p in net.parameters()))
        fixed=inputs(feature,slice(None),cfg)
        plans[label,"head"]=lambda net=net,fixed=fixed:net(fixed)
        plans[label,"base"]=base_fn
        plans[label,"release"]=hot
        existing=candidate_output(study,view,entry,step,basis)
        physical=view.data.p[ix].double()+existing[ix]
        actual=hot()
        assert float((actual-physical).abs().max())<1e-6,(arm,step)
        if historical:
            plans[label,"cache_read"]=lambda:load_cache(path,device)
            plans[label,"missing"]=miss
            plans[label,"recompute"]=cold
            assert torch.equal(miss(),initial.forecast)
        checks={"release":hot}
        if historical:
            checks.update(missing=miss,recompute=cold)
        for mode,fn in checks.items():
            labels=[]
            def hook(_,args):
                if len(labels)%4==0:
                    assert not torch.count_nonzero(args[0])
                labels.append(int(args[1].item()))
            handle=backbone.net.register_forward_pre_hook(hook)
            try:
                estimate=fn()
            finally:
                handle.remove()
            assert labels==LABELS*(2 if mode=="recompute" else 1)
            traces.append(dict(arm=label,mode=mode,labels=labels,forecast_sha256=tensor_sha(estimate),model_sha256=row["sha256"]))
    generator=np.random.default_rng(config["seed"])
    ids=sorted(plans)
    results=[]
    for index in range(-config["warmup"],config["repeats"]):
        for order,choice in enumerate(generator.permutation(len(ids))):
            arm,mode=ids[choice]
            fn=plans[arm,mode]
            torch.cuda.synchronize(device)
            memory=torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start=perf_counter()
            fn()
            torch.cuda.synchronize(device)
            elapsed=(perf_counter()-start)*1000
            peak=torch.cuda.max_memory_allocated(device)
            if index>=0:
                results.append(dict(round=index,order=order,arm=arm,mode=mode,ms=elapsed,peak_bytes=peak,incremental_peak=peak-memory))
    baseline={r["round"]:r["ms"] for r in results if (r["arm"],r["mode"])==("B","release")}
    summaries=[]
    for (arm,mode),sample in grouped(results,("arm","mode")).items():
        values=[r["ms"] for r in sample]
        diff=[r["ms"]-baseline[r["round"]] for r in sample] if mode=="release" else []
        total,head=params[arm]
        summaries.append(dict(arm=arm,mode=mode,ms_median=median(values),ms_min=min(values),ms_max=max(values),
            paired_delta_B=median(diff) if diff else None,paired_delta_B_min=min(diff) if diff else None,paired_delta_B_max=max(diff) if diff else None,
            parameters=total,head_parameters=head,cache_tensor_bytes=amount,cache_file_bytes=previous_file,
            peak_bytes=max(r["peak_bytes"] for r in sample),incremental_peak_bytes=max(r["incremental_peak"] for r in sample),
            hardware=torch.cuda.get_device_name(device),warmup=config["warmup"],repeats=config["repeats"],batch=1))
    table(OUT/"inference_cost.csv",summaries)
    table(OUT/"inference_rounds.csv",results)
    return dict(cache_version=cache.version,cache_target=cache.target,weights=dict(b.weights),traces=traces,
                case=view.data.cases[ix.start],cache_bytes=amount)
