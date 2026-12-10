"""Replay only the previously issued MeshGraphNets and NTNU development records."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from direction_data import HERE,device,features_from,physical,file_hash
from cadence_data import Context,SCOPE
from score_alignment import models,METRICS
from alignment_inputs import model_inputs
from score_differential import trace
from signed_net import FREE_ARMS
from replay_development import packets

@torch.inference_mode()
def run(models_dir,seeds,steps,arms):
    device()
    nets,hashes=models(models_dir,seeds,steps,arms)
    context=Context()
    out=models_dir/"development"
    out.mkdir(exist_ok=True)
    rows=[]
    for role in ("meshgraphnets","ntnu"):
        for raw,meta in packets(role):
            x,y,b,v=[raw[n].cuda().contiguous() for n in ("x","y","b","v")]
            ctx,refs=context(x,b,v)
            z=features_from(x,ctx["support"].float(),refs)
            for name in ("mag","odd","u"):
                z[name]=z[name].half()
            h=physical(z["h"])
            zeros=torch.zeros_like(h)
            for seed in seeds:
                head=[dict(r,seed=seed) for r in meta]
                for a,net in refs.items():
                    rows.extend(trace(head,a,net,y,h,zeros,zeros))
                for a in arms:
                    d=physical(nets[a,seed](*model_inputs(z,slice(None),a)))
                    rows.extend(trace(head,a,h+d,y,h,zeros,d))
            print(role,meta[0]["file"],len(meta),flush=True)
    data=pd.DataFrame(rows)
    g=["role","domain","seed","arm","file"]
    f=data.groupby(g)[METRICS].mean()
    for name,mask in (("first",data.lead==1),("early5",data.lead<=5),("late5",data.lead>=16)):
        f[name]=data[mask].groupby(g).mse.mean()
    f.to_csv(out/"files.csv")
    f.groupby(level=g[:4]).mean().to_csv(out/"domains.csv")
    data.to_csv(out/"physical_leads.csv.gz",index=False)
    identities={r:file_hash(SCOPE/f"cohorts/ntnu/{r}_cache.json") for r in ("meshgraphnets","ntnu")}
    (out/"scope.json").write_text(json.dumps(dict(weights=hashes,loaded_prior_cache=identities,new_native=0,
        new_confirmation_records=0),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7,109])
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--arms",nargs="+",choices=FREE_ARMS,default=FREE_ARMS)
    p.add_argument("--out",type=Path,default=HERE/"neural_free")
    a=p.parse_args()
    run(a.out,a.seeds,a.steps,a.arms)
