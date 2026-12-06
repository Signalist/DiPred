"""Replay already scored facilities without re-opening any held prospective payload."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch

from differential_data import HERE,SCOPE,FrozenContexts,device,file_hash
from differential_model import ARMS
from field_variants import ALL_ARMS,ANCHOR_ARMS,field
from train_differential import AMP
from score_differential import trace
from issued import Library
from mix import ReverseMix
from state_data import digest,UNIT

NTNU=SCOPE/"cohorts/ntnu"
sys.path.insert(0,str(NTNU))
from new_panel import verified
from panel_data import LOCAL,Native,restored


def packets(role):
    path=NTNU/f"{role}_cache.json"
    lock=verified(role)
    index=json.loads(path.read_text())
    assert lock==index["binding"]
    from new_panel import row_meta
    source_roles=dict(ntnu=("reservation.json","records"),meshgraphnets=("mesh_reservation.json","selected"))
    meta,key=source_roles[role]
    records=json.loads((NTNU/meta).read_text())[key]
    for j,(rec,mapping) in enumerate(zip(index["records"],records)):
        if not rec["cache_sha"]:
            continue
        field=LOCAL/f"{role}_frozen_issue"/f"{j:03d}.pt"
        assert field.is_file() and file_hash(field)==rec["cache_sha"]
        raw=torch.load(field,map_location="cpu")
        assert digest(raw["x"])==rec["x_sha"] and digest(raw["y"])==rec["y_sha"]
        keys=[dict(row_meta(role,mapping,o),role=role) for o in rec["eligible_origins"]]
        yield raw,keys


@torch.inference_mode()
def replay(roles,seeds,budget,arms,output):
    device()
    benchmark=Library()
    cues=FrozenContexts()
    convex=ReverseMix("expanded","logit")
    old=Native()
    simple=restored("simple_fit",42)
    models={}
    hashes={}
    for a in arms:
        for seed in seeds:
            path=HERE/f"{a}_{seed}_{budget}.pt"
            p=torch.load(path,map_location="cpu")
            m=field(a).cuda().eval()
            m.load_state_dict(p["weights"])
            models[a,seed]=m
            hashes[path.name]=file_hash(path)
    output.mkdir(exist_ok=True,parents=True)
    data={role:file_hash(NTNU/f"{role}_cache.json") for role in roles}
    (output/"replay_identity.json").write_text(json.dumps(dict(scope="Previous open facility development replay",model=hashes,
                    cache=data,budget=budget,code=file_hash(Path(__file__))),indent=2)+"\n")
    records=[]
    for role in roles:
        for raw, keys in packets(role):
            x,y,b,v=[raw[n].cuda() for n in ("x","y","b","v")]
            fields=benchmark(x,b,v)
            memory,m=cues.caches(x,fields,b)
            f={arm:(h.float(),memory.float(),q.float(),center,s) for arm,(h,q,s,center) in m.items()}
            center=m["full"][-1]
            zero=torch.zeros_like(center)
            sf=b+UNIT*simple.encoder((x-old.mean)/old.std,(b-old.mean)/old.std)
            stable=dict(native=b,strong_direct=v,simple_refit=sf,linear=raw["linear"].cuda(),ridge=center,
                        logit=convex.from_fields(x,fields),fforma6=fields[:,:,0],empirical=fields[:,:,1],
                        history_center=m["history"][-1],last=x[:,:,-1:].expand_as(x),mean=x.mean(2,True).expand_as(x))
            for seed in seeds:
                tags=[dict(r,seed=seed) for r in keys]
                for arm,p in stable.items():
                    records.extend(trace(tags,arm,p,y,center,zero,zero))
                for arm in arms:
                    inputs=f["history" if arm=="history" else "full"]
                    if arm in ANCHOR_ARMS:
                        inputs=(*inputs[:3],m["history"][-1],inputs[-1])
                    with torch.autocast(device_type="cuda",dtype=AMP):
                        p,c,d,_=models[arm,seed](*inputs,details=True)
                    records.extend(trace(tags,arm,p,y,inputs[3],c,d))
                    if arm in ANCHOR_ARMS:
                        with torch.autocast(device_type="cuda",dtype=AMP):
                            slow,coarse,local,_=models[arm,seed](*f["history"],details=True)
                        records.extend(trace(tags,arm+"_x_query",slow,y,inputs[3],coarse,local))
            print(role,keys[0]["file"],len(keys),flush=True)
    df=pd.DataFrame(records)
    df.to_csv(output/"physical_leads.csv.gz",index=False)
    ids=["role","domain","file","arm","seed"]
    f=df.groupby(ids)[["mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","curl_mse","div_mse"]].mean()
    for k,mask in (("first",df.lead==1),("early5",df.lead<=5),("late5",df.lead>=16)):
        f[k]=df[mask].groupby(ids).mse.mean()
    f.to_csv(output/"file_scores.csv")
    f.groupby(level=["role","domain","arm","seed"]).mean().to_csv(output/"domains.csv")
    df.groupby(ids+["lead"]).mse.mean().groupby(level=["role","domain","arm","seed","lead"]).mean().to_csv(output/"curves.csv")

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--roles",nargs="+",choices=["meshgraphnets","ntnu"],default=["meshgraphnets","ntnu"])
    a.add_argument("--seeds",nargs="+",type=int,default=[42,7,109])
    a.add_argument("--budget",type=int,default=900)
    a.add_argument("--arms",nargs="+",choices=ALL_ARMS,default=ARMS)
    a.add_argument("--output",type=Path,default=HERE/"development")
    arg=a.parse_args()
    replay(arg.roles,arg.seeds,arg.budget,arg.arms,arg.output)
