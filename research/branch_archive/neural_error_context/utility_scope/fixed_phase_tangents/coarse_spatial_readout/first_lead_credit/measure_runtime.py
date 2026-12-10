"""Benchmark equal-capacity correction heads on one real window at a time."""

from pathlib import Path

import pandas as pd
import torch

from differential_data import Support
from field_data import development
from fit_dynamic import setup
from fit_phase import save, trusted
from spatial_model import SpatialCorrector
from stage_refinement_fields import filestamp
import train_coverage as original


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"/"runtime"


@torch.no_grad()
def run():
    setup()
    torch.backends.cuda.matmul.allow_tf32=False
    packet=dict(development(Support()))["strong"]
    query=packet["query"]["empty_recurrent"]
    device=torch.cuda.get_device_name()
    results=[]
    models={}
    for name in ("mixed_w16","parallel","first_weighted"):
        model=SpatialCorrector(width=16).cuda().eval()
        models[name]=model
    for g,rows in packet["meta"].groupby("group"):
        key=str(int(g))
        rng={"mixed_w16":original.OUT/key/"mixed_w16"}
        rng.update({k:HERE/"results"/k/key/"model" for k in models if k!="mixed_w16"})
        for k,m in models.items():
            p=rng[k]
            trusted(p,"step384.pt")
            m.load_state_dict(torch.load(p/"step384.pt",map_location="cpu",weights_only=True))
        for rate,section in rows.groupby("rate"):
            i=int(section.index[0])
            q=query[i:i+1]
            s=packet["scale"][i:i+1]
            b=packet["center"][i:i+1]
            for repeat in range(10):
                keys=list(models)
                pivot=repeat%len(keys)
                for name in keys[pivot:]+keys[:pivot]:
                    model=models[name]
                    if repeat==0:
                        for _ in range(4):
                            model(q,s,name!="parallel")
                        torch.cuda.synchronize()
                    start=torch.cuda.Event(enable_timing=True)
                    end=torch.cuda.Event(enable_timing=True)
                    start.record()
                    out=model(q,s,name!="parallel")[0]+b
                    end.record()
                    end.synchronize()
                    assert out.shape==b.shape and out.isfinite().all()
                    results.append(dict(group=int(g),rate=int(rate),repeat=repeat,arm=name,
                                        parameters=sum(p.numel() for p in model.parameters()),
                                        head_milliseconds=start.elapsed_time(end)))
    OUT.mkdir(exist_ok=True)
    rows=pd.DataFrame(results)
    rows.to_csv(OUT/"raw.csv",index=False)
    summary=rows.groupby("arm").head_milliseconds.agg(["median","mean","min","max"])
    summary.to_csv(OUT/"summary.csv")
    save(OUT,code=filestamp(__file__),device=device,scope="cached batch-one correction and add-back",
         new_native_denoises=0,new_confirmation_opened=0)
    print(summary.to_string(),flush=True)


if __name__=="__main__":
    run()
