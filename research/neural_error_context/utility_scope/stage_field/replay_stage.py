"""Evaluate frozen candidates on already opened, hash-bound development windows."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from stage_data import HERE,DIFF,AMP,device,q_patch,refill,history_endpoint,packets
from stage_model import ARMS,point_packets
from score_stage import descendants,METRICS
from differential_data import FrozenContexts,output_cues
from replay_development import packets as old_packets
from score_differential import trace
from issued import Library
from state_data import Native,file_hash


@torch.inference_mode()
def run(roles,arms,seeds,steps):
    device()
    models=descendants(arms,seeds,steps)
    center=history_endpoint()
    history=FrozenContexts(("history",))
    library=Library()
    sd=Native().std
    output=HERE/"development"
    output.mkdir(exist_ok=True)
    ref=DIFF/"development/physical_leads.csv.gz"
    old=pd.read_csv(ref,low_memory=False)
    key=["role","file","member","origin","rate","lead"]
    refs=("native","simple_refit","strong_direct","empirical","fforma6","logit","linear","ridge","history","potential",
          "direct","last","mean","history_center")
    old=old[(old.seed==42)&old.role.isin(roles)&old.arm.isin(refs)]
    old=old.assign(arm=lambda a:a.arm.replace({"history":"older_history","potential":"older_differential",
                                              "direct":"older_direct","history_center":"older_history_center","last":"persistence"}))
    jobs=[]
    for r in roles:
        for raw,rows in old_packets(r):
            x,y,b,v,f=[raw[k].cuda() for k in ("x","y","b","v","f")]
            z=library(x,b,v)
            m,hq=history.caches(x,z,b)
            h,q0,scale,prior=hq["history"]
            h,m,q0=h.float(),m.float(),q0.float()
            with torch.autocast(device_type="cuda",dtype=AMP):
                fixed= center(h,m,q0,prior,scale)
            extra=q_patch(x,v,fixed,scale).float()
            q0=refill(q0,extra,history=True)
            _,q,_=output_cues(x,z,b,fixed)
            q=refill(q.float(),extra)
            stage=packets(f,sd,scale).float()
            zero=torch.zeros_like(fixed)
            for seed in seeds:
                tags=[dict(a,seed=seed) for a in rows]
                jobs.extend(trace(tags,"fixed_H",fixed,y,fixed,zero,zero))
                for arm in arms:
                    model=models[arm,seed]
                    inp=(h,m,q0 if arm=="history" else q,fixed,scale,stage)
                    with torch.autocast(device_type="cuda",dtype=AMP):
                        a,c,d,_,_=model(*inp,details=True)
                    jobs.extend(trace(tags,arm,a,y,fixed,c,d))
                    if arm=="stage":
                        with torch.autocast(device_type="cuda",dtype=AMP):
                            aa,cc,dd,_,_=model(h,m,q0,fixed,scale,point_packets(q0),details=True)
                        jobs.extend(trace(tags,"stage_x_query_replacement",aa,y,fixed,cc,dd))
            print(r,rows[0]["file"],len(rows),flush=True)
    new=pd.DataFrame(jobs)
    assert new[key].drop_duplicates().merge(old[key].drop_duplicates(),on=key,validate="one_to_one").shape[0]==len(new[key].drop_duplicates())
    f=pd.concat([new,*[old.assign(seed=s) for s in seeds]],ignore_index=True)
    assert not f.duplicated(key+["seed","arm"]).any()
    f.to_csv(output/"physical_leads.csv.gz",index=False)
    ids=["role","domain","arm","seed","file"]
    t=f.groupby(ids)[list(METRICS)].mean()
    for label,mask in (("first",f.lead==1),("early5",f.lead<=5),("late5",f.lead>=16)):
        t[label]=f[mask].groupby(ids).mse.mean()
    t.to_csv(output/"files.csv")
    t.groupby(level=ids[:4]).mean().to_csv(output/"domains.csv")
    dep={f"{a}_{s}_{steps}.pt":file_hash(HERE/f"{a}_{s}_{steps}.pt") for a in arms for s in seeds}
    (output/"receipt.json").write_text(json.dumps(dict(old_cache_only=True,new_denoises=0,readout=dep,reference_sha=file_hash(ref),
              source_panel={r:file_hash(HERE.parent/f"cohorts/ntnu/{r}_cache.json") for r in roles}),indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--roles",nargs="+",choices=("meshgraphnets","ntnu"),default=["meshgraphnets","ntnu"])
    a.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a.add_argument("--seeds",nargs="+",type=int,default=[42])
    a.add_argument("--steps",type=int,default=900)
    x=a.parse_args()
    run(x.roles,x.arms,x.seeds,x.steps)
