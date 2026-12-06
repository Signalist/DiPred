"""Use the two already-open facilities as frozen development stress tests."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from cadence_data import HERE,SCOPE,Context,device,AMP,file_hash
from score_cadence import load_weights,METRICS
from score_differential import trace
from fit_state import restored
from state_data import Native,UNIT
from fit_cadence import ARMS
from replay_development import packets

@torch.inference_mode()
def replay(seeds,steps,arms,root):
    device()
    heads,manifest=load_weights(arms,seeds,steps)
    context=Context()
    native=Native()
    simple=restored('simple_fit',42)
    root.mkdir(exist_ok=True,parents=True)
    raw=[]
    for role in ("meshgraphnets","ntnu"):
        for obj,keys in packets(role):
            x,y,b,v=[obj[n].cuda().contiguous() for n in ("x","y","b","v")]
            fields,refs=context(x,b,v)
            refs["simple_refit"]=b+UNIT*simple.encoder((x-native.mean)/native.std,(b-native.mean)/native.std)
            if "linear" in obj:
                refs["linear"]=obj["linear"].cuda()
            z=torch.zeros_like(y)
            for s in seeds:
                rows=[dict(r,seed=s) for r in keys]
                for a,d in refs.items():
                    raw.extend(trace(rows,a,d,y,fields["center"],z,z))
                for a in arms:
                    net=heads[a,s]
                    q="history_issue" if a=="history" else "issue"
                    with torch.autocast(device_type="cuda",dtype=AMP):
                        p,low,detail,_,_=net(*[fields[k].float() for k in ("hist","support",q,"center","scale")],
                                                None,details=True)
                    raw.extend(trace(rows,a,p,y,fields["center"],low,detail))
            print(role,keys[0]["file"],len(keys),flush=True)
    x=pd.DataFrame(raw)
    x.to_csv(root/"physical_leads.csv.gz",index=False)
    idx=["role","domain","arm","seed","file"]
    f=x.groupby(idx)[list(METRICS)].mean()
    for a,m in (("first",x.lead==1),("early5",x.lead<=5),("late5",x.lead>=16)):
        f[a]=x[m].groupby(idx).mse.mean()
    f.to_csv(root/"files.csv")
    f.groupby(level=idx[:4]).mean().to_csv(root/"domains.csv")
    x.groupby(idx+["lead"]).mse.mean().groupby(level=idx[:4]+["lead"]).mean().to_csv(root/"curves.csv")
    (root/"receipt.json").write_text(json.dumps(dict(reopened=False,old_cache_replay=True,denoises=0,
             weights=manifest,archives={r:file_hash(SCOPE/f"cohorts/ntnu/{r}_cache.json")
                           for r in ("meshgraphnets","ntnu")}),indent=2)+"\n")

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",type=int,nargs="+",default=[42])
    a.add_argument("--steps",type=int,default=900)
    a.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a.add_argument("--output",type=Path,default=HERE/"development")
    p=a.parse_args()
    replay(p.seeds,p.steps,p.arms,p.output)
